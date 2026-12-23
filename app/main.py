import hashlib, hmac, json, logging, os, threading, time, uuid
from contextlib import asynccontextmanager
import joblib, jwt, numpy as np, redis, xgboost as xgb
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import JSON, Column, Float, String, create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, declarative_base
from . import stream as tx_stream
from . import train
from .features import FEATURES, Store, build

SECRET = os.environ["JWT_SECRET"]
USERS = {"admin": (os.environ["ADMIN_PASSWORD"], "admin"),
         "analyst": (os.environ["ANALYST_PASSWORD"], "analyst")}
def _normalize_db_url(url: str) -> str:
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+psycopg2://", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url

DB_URL = _normalize_db_url(os.getenv("DATABASE_URL", "sqlite:///sentinel.db"))
connect_args = {"check_same_thread": False, "timeout": 15} if DB_URL.startswith("sqlite") else {}
engine = create_engine(DB_URL, connect_args=connect_args)
Base = declarative_base()

class Tx(Base):
    __tablename__ = "transactions"
    id = Column(String, primary_key=True)
    user_id = Column(String)
    amount = Column(Float)
    score = Column(Float)
    raw_score = Column(Float)
    shadow = Column(Float)
    expected_loss = Column(Float)
    decision = Column(String)
    reasons = Column(JSON)
    features = Column(JSON)
    created = Column(Float, index=True)
    review = Column(String, default="PENDING")
    reviewer = Column(String)

def _ensure_columns():
    cols = {c["name"] for c in inspect(engine).get_columns("transactions")}
    with engine.begin() as conn:
        for name, ddl in (("raw_score", "FLOAT"), ("expected_loss", "FLOAT")):
            if name not in cols:
                conn.execute(text(f"ALTER TABLE transactions ADD COLUMN {name} {ddl}"))

Base.metadata.create_all(engine)
_ensure_columns()

def _load_or_upgrade_bundle():
    path = f"{train.DIR}/bundle.joblib"
    if not os.path.exists(path):
        return train.train()
    loaded = joblib.load(path)
    if "calibrators" not in loaded or "thresholds" not in loaded:
        return train.train()
    return loaded

bundle = _load_or_upgrade_bundle()
store = Store(redis.from_url(os.environ["REDIS_URL"]) if os.getenv("REDIS_URL") else None)
bundle_lock = threading.Lock()
retrain_lock = threading.Lock()

@asynccontextmanager
async def lifespan(_app: FastAPI):
    stop_evt = threading.Event()
    worker = None
    if os.getenv("LOCAL_STREAM") == "1" and not os.getenv("REDIS_URL"):
        interval = float(os.getenv("STREAM_INTERVAL", 1.5))
        def _loop():
            while not stop_evt.is_set():
                try:
                    _score_event(Event(**tx_stream._sample_event()))
                except Exception:
                    pass
                stop_evt.wait(interval)
        worker = threading.Thread(target=_loop, daemon=True)
        worker.start()
    try:
        yield
    finally:
        stop_evt.set()
        if worker:
            worker.join(timeout=2)

app = FastAPI(title="SENTINEL", lifespan=lifespan)
SCORED = Counter("sentinel_scored_total", "Transactions scored", ["decision"])
LATENCY = Histogram("sentinel_latency_seconds", "Scoring latency")
AUDIT_LOG = logging.getLogger("sentinel.audit")

ROLE_CAPABILITIES = {
    "viewer":  {"can_view": True, "can_review": False, "can_promote": False, "can_retrain": False, "can_dlq": False},
    "analyst": {"can_view": True, "can_review": True,  "can_promote": False, "can_retrain": False, "can_dlq": False},
    "admin":   {"can_view": True, "can_review": True,  "can_promote": True,  "can_retrain": True,  "can_dlq": True},
}

class TokenBucketLimiter:
    """Thread-safe per-IP token bucket limiter for public demo endpoints."""
    def __init__(self, capacity: float = 10.0, refill_per_sec: float = 0.25):
        self.capacity, self.refill_per_sec = capacity, refill_per_sec
        self.buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            if len(self.buckets) > 2000:
                cutoff = now - (self.capacity / self.refill_per_sec)
                self.buckets = {k: v for k, v in self.buckets.items() if v[1] >= cutoff}
            tokens, last = self.buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_sec)
            if tokens < 1.0:
                retry_after = max(1, int((1.0 - tokens) / self.refill_per_sec))
                raise HTTPException(
                    status_code=429,
                    detail="Too many role switches. Try again shortly.",
                    headers={"Retry-After": str(retry_after)},
                )
            self.buckets[key] = (tokens - 1.0, now)

demo_limiter = TokenBucketLimiter(capacity=10.0, refill_per_sec=0.25)

def _verify_password(plain: str, stored: str) -> bool:
    if stored.startswith("pbkdf2_sha256$"):
        _, iters, salt_hex, hash_hex = stored.split("$", 3)
        digest = hashlib.pbkdf2_hmac("sha256", plain.encode(), bytes.fromhex(salt_hex), int(iters)).hex()
        return hmac.compare_digest(digest, hash_hex)
    return hmac.compare_digest(plain, stored)

def require_predict_key(x_api_key: str | None = Header(default=None)):
    expected = os.getenv("PREDICT_API_KEY", "")
    if expected and (not x_api_key or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Invalid or missing API key")

def _decode_token(raw: str) -> dict:
    try:
        return jwt.decode(raw, SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid token")

def auth(*roles):
    def check(cred=Depends(HTTPBearer())):
        user = _decode_token(cred.credentials)
        if user["role"] not in roles:
            raise HTTPException(403, "Not allowed")
        return user
    return check

def auth_or_demo(*roles):
    def check(cred=Depends(HTTPBearer(auto_error=False))):
        if cred is not None:
            user = _decode_token(cred.credentials)
            if user["role"] not in roles:
                raise HTTPException(403, "Not allowed")
            return user
        if os.getenv("DEMO_MODE", "0") == "1":
            return {"sub": "public_viewer", "role": "viewer"}
        raise HTTPException(401, "Not authenticated")
    return check

def _issue_token(username: str, role: str, *, ttl_minutes: int = 120, is_demo: bool = False) -> tuple[str, dict]:
    claims = {
        "sub": username,
        "role": role,
        "is_demo": is_demo,
        "jti": uuid.uuid4().hex[:12],
        "scopes": [k for k, v in ROLE_CAPABILITIES[role].items() if v],
        "exp": int(time.time()) + ttl_minutes * 60,
    }
    return jwt.encode(claims, SECRET, "HS256"), claims

class Login(BaseModel):
    username: str
    password: str

class Event(BaseModel):
    id: str
    user_id: str
    amount: float = Field(gt=0, allow_inf_nan=False)
    tx_type: str = "PAYMENT"
    location: str = "IN"
    balance: float = Field(5000, ge=0)

def row(t):
    return {c.name: getattr(t, c.name) for c in Tx.__table__.columns if c.name != "features"}

def _model_summary(b):
    return {
        "champion": b["champion"],
        "challenger": b["challenger"],
        "dataset": b.get("dataset", "synthetic"),
        "rows": b.get("rows", 20000),
        "version": b.get("version"),
        "trained_at": b.get("trained_at"),
        "feedback_samples": b.get("feedback_samples", 0),
        "thresholds": b["thresholds"],
        "metrics": b["metrics"],
        "cost_config": b.get("cost_config"),
    }

@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "dashboard.html"))

@app.get("/health")
def health():
    with bundle_lock:
        champ, ver = bundle["champion"], bundle.get("version")
    return {"status": "ok", "champion": champ, "version": ver,
            "demo_mode": os.getenv("DEMO_MODE", "0") == "1"}

@app.get("/model")
def model_info(user=Depends(auth_or_demo("admin", "analyst"))):
    with bundle_lock:
        return _model_summary(bundle)

@app.post("/login")
def login(body: Login):
    user = USERS.get(body.username)
    if not user or not _verify_password(body.password, user[0]):
        raise HTTPException(401, "Wrong username or password")
    tok, claims = _issue_token(body.username, user[1])
    return {"token": tok, "access_token": tok, "token_type": "bearer",
            "role": user[1], "exp": claims["exp"], "jti": claims["jti"]}

@app.get("/auth/session")
def session_capabilities(request: Request):
    """Return server-verified role, scopes, and expiry for the active session."""
    demo_enabled = os.getenv("DEMO_MODE", "0") == "1"
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.startswith("Bearer "):
        try:
            payload = _decode_token(auth_hdr.split(" ", 1)[1])
            role = payload.get("role", "viewer")
            caps = ROLE_CAPABILITIES.get(role, ROLE_CAPABILITIES["viewer"])
            return {
                "authenticated": True,
                "sub": payload.get("sub"),
                "role": role,
                "is_demo": bool(payload.get("is_demo", False)),
                "exp": payload.get("exp"),
                "jti": payload.get("jti"),
                "scopes": payload.get("scopes", [k for k, v in caps.items() if v]),
                "capabilities": caps,
                "demo_mode": demo_enabled,
            }
        except HTTPException:
            pass
    return {
        "authenticated": False,
        "sub": "public_viewer",
        "role": "viewer",
        "is_demo": False,
        "exp": None,
        "jti": None,
        "scopes": ["can_view"],
        "capabilities": ROLE_CAPABILITIES["viewer"],
        "demo_mode": demo_enabled,
    }

@app.post("/auth/demo/{role}")
def demo_login(role: str, request: Request):
    """Issue a short-lived (20m), explicitly scoped demo JWT with per-IP rate limiting."""
    if os.getenv("DEMO_MODE", "0") != "1":
        raise HTTPException(403, "Demo login disabled")
    if role not in {"analyst", "admin"}:
        raise HTTPException(400, "Invalid role")
    client_ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown").split(",")[0].strip()
    demo_limiter.check(f"demo:{client_ip}")
    tok, claims = _issue_token(f"demo_{role}", role, ttl_minutes=20, is_demo=True)
    AUDIT_LOG.info("demo_role_switch sub=%s role=%s jti=%s ip=%s", claims["sub"], role, claims["jti"], client_ip)
    return {
        "token": tok,
        "access_token": tok,
        "token_type": "bearer",
        "role": role,
        "is_demo": True,
        "exp": claims["exp"],
        "jti": claims["jti"],
        "capabilities": ROLE_CAPABILITIES[role],
    }

def _score_event(e: Event) -> dict:
    start = time.perf_counter()
    with Session(engine) as db:
        if old := db.get(Tx, e.id):
            return row(old) | {"duplicate": True}
        f = build(e.model_dump(), store, time.time())
        x = np.array([list(f.values())], dtype=np.float32)
        with bundle_lock:
            champ, chall = bundle["champion"], bundle["challenger"]
            m, cal = bundle["models"], bundle["calibrators"]
            thr = bundle["thresholds"][champ]
        raw_score = float(m[champ].predict_proba(x)[0, 1])
        score = float(cal[champ].predict_proba(x)[0, 1])
        shadow = float(cal[chall].predict_proba(x)[0, 1])
        if champ == "xgboost":   # exact TreeSHAP built into the libraries
            contrib = m["xgboost"].get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0]
        else:
            contrib = m["lightgbm"].predict(x, pred_contrib=True)[0]
        top = sorted(zip(FEATURES, contrib[:-1].tolist()), key=lambda k: -abs(k[1]))[:4]
        decision = "BLOCK" if score >= thr["block"] else "REVIEW" if score >= thr["review"] else "APPROVE"
        t = Tx(id=e.id, user_id=e.user_id, amount=e.amount, score=score, raw_score=raw_score,
               shadow=shadow, expected_loss=round(score * e.amount, 2), decision=decision,
               reasons=top, features=list(f.values()), created=time.time())
        db.add(t)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            if old := db.get(Tx, e.id):
                return row(old) | {"duplicate": True}
            raise
        SCORED.labels(t.decision).inc()
        LATENCY.observe(time.perf_counter() - start)
        return row(t)

@app.post("/predict")
def predict(e: Event, _=Depends(require_predict_key)):
    return _score_event(e)

@app.get("/transactions")
def transactions(decision: str | None = None, review: str | None = None,
                 limit: int = 50, user=Depends(auth_or_demo("admin", "analyst"))):
    with Session(engine) as db:
        q = db.query(Tx)
        if decision:
            q = q.filter(Tx.decision == decision)
        if review:
            q = q.filter(Tx.review == review)
        return [row(t) for t in q.order_by(Tx.created.desc()).limit(min(max(limit, 1), 200))]

@app.post("/review/{tx_id}/{verdict}")
def review(tx_id: str, verdict: str, user=Depends(auth("admin", "analyst"))):
    if verdict not in {"FRAUD", "SAFE"}:
        raise HTTPException(422, "Use FRAUD or SAFE")
    with Session(engine) as db:
        t = db.get(Tx, tx_id)
        if not t:
            raise HTTPException(404, "Not found")
        t.review, t.reviewer = verdict, user["sub"]
        db.commit()
        return row(t)

def _psi(ref_col: np.ndarray, cur_col: np.ndarray) -> float:
    """Compute Population Stability Index for discrete or continuous features."""
    uniq = np.unique(ref_col)
    if len(uniq) <= 10:
        p_counts = np.array([(ref_col == v).sum() for v in uniq] + [0], dtype=float)
        q_counts = np.array([(cur_col == v).sum() for v in uniq] + [(~np.isin(cur_col, uniq)).sum()], dtype=float)
    else:
        edges = np.unique(np.quantile(ref_col, np.linspace(0, 1, 11))[1:-1])
        if len(edges) and edges[-1] == ref_col.max():
            edges = edges[:-1]
        n_bins = len(edges) + 1
        p_counts = np.bincount(np.searchsorted(edges, ref_col, "left"), minlength=n_bins).astype(float)
        q_counts = np.bincount(np.searchsorted(edges, cur_col, "left"), minlength=n_bins).astype(float)
    p = p_counts / len(ref_col) + 1e-4
    q = q_counts / len(cur_col) + 1e-4
    return round(float(((q - p) * np.log(q / p)).sum()), 3)

@app.get("/drift")
def drift(user=Depends(auth_or_demo("admin", "analyst"))):
    """Population Stability Index per feature and calibrated score; above 0.2 means drifted."""
    with Session(engine) as db:
        rows = db.query(Tx.features, Tx.score).order_by(Tx.created.desc()).limit(500).all()
    if len(rows) < 100:
        return {"status": f"need 100 transactions, have {len(rows)}"}
    cur = np.array([r[0] for r in rows], dtype=np.float32)
    cur_scores = np.array([r[1] for r in rows], dtype=np.float32)
    with bundle_lock:
        ref, ref_scores = bundle["reference"], bundle.get("ref_scores")
    out = {name: _psi(ref[:, i], cur[:, i]) for i, name in enumerate(FEATURES)}
    score_psi = _psi(ref_scores, cur_scores) if ref_scores is not None and len(ref_scores) else 0.0
    return {"psi": out, "drifted": [k for k, v in out.items() if v > .2],
            "score_psi": score_psi, "score_drifted": score_psi > .2}

@app.post("/promote")
def promote(user=Depends(auth("admin"))):
    with bundle_lock:
        bundle["champion"], bundle["challenger"] = bundle["challenger"], bundle["champion"]
        joblib.dump(bundle, f"{train.DIR}/bundle.joblib")
        champ = bundle["champion"]
    return {"champion": champ}

@app.post("/retrain")
def retrain(force: bool = False, gate: bool = True, user=Depends(auth("admin"))):
    """Retrain models incorporating chronological analyst feedback with shadow promotion gating."""
    with retrain_lock:
        with Session(engine) as db:
            reviewed = (db.query(Tx.features, Tx.review)
                        .filter(Tx.review.in_(["FRAUD", "SAFE"]))
                        .order_by(Tx.created.asc()).all())
        if not reviewed and not force:
            raise HTTPException(400, "Need at least 1 reviewed transaction (or pass ?force=true)")
        feedback = None
        if reviewed:
            X_fb = np.array([r[0] for r in reviewed], dtype=np.float32)
            y_fb = np.array([1 if r[1] == "FRAUD" else 0 for r in reviewed], dtype=np.int64)
            feedback = (X_fb, y_fb)
        candidate = train.train(feedback=feedback, save=False)
        with bundle_lock:
            cur_champ = bundle["champion"]
            cur_pr = bundle["metrics"][cur_champ]["pr_auc"]
            new_champ = candidate["champion"]
            new_pr = candidate["metrics"][new_champ]["pr_auc"]
            if not gate or new_pr >= cur_pr - 0.005:
                bundle.clear()
                bundle.update(candidate)
                status = "promoted"
            else:
                chall = next(k for k in candidate["models"] if k != cur_champ)
                bundle["models"][chall] = candidate["models"][chall]
                bundle["calibrators"][chall] = candidate["calibrators"][chall]
                bundle["thresholds"][chall] = candidate["thresholds"][chall]
                bundle["metrics"][chall] = candidate["metrics"][chall]
                bundle["challenger"] = chall
                bundle["feedback_samples"] = candidate["feedback_samples"]
                status = "shadowed"
            joblib.dump(bundle, f"{train.DIR}/bundle.joblib")
            summary = _model_summary(bundle)
        return {"status": status} | summary

@app.get("/dlq")
def list_dlq(limit: int = 50, user=Depends(auth("admin"))):
    if not store.redis:
        return {"status": "redis disabled", "count": 0, "entries": []}
    raw = store.redis.xrevrange("tx:dlq", count=min(max(limit, 1), 100))
    entries = [{"id": mid.decode() if isinstance(mid, bytes) else mid,
                **{(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
                   for k, v in fields.items()}} for mid, fields in raw]
    return {"count": store.redis.xlen("tx:dlq"), "entries": entries}

@app.post("/dlq/replay")
def replay_dlq(limit: int = 20, user=Depends(auth("admin"))):
    if not store.redis:
        raise HTTPException(503, "Redis not configured")
    raw = store.redis.xrange("tx:dlq", count=min(max(limit, 1), 100))
    replayed, skipped = 0, 0
    for mid, fields in raw:
        data = fields.get(b"data") if b"data" in fields else fields.get("data", "")
        text_data = data.decode() if isinstance(data, bytes) else data
        try:
            Event.model_validate_json(text_data)
            store.redis.xadd("tx", {"data": text_data}, maxlen=10000)
            store.redis.xdel("tx:dlq", mid)
            replayed += 1
        except Exception:
            skipped += 1
    return {"replayed": replayed, "skipped": skipped}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type="text/plain")
