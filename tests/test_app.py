import csv, hashlib, json, os, tempfile, uuid
import httpx
d = tempfile.mkdtemp()
os.environ.update(JWT_SECRET="test-secret-that-is-long-enough-123", ADMIN_PASSWORD="a", ANALYST_PASSWORD="b",
                  ARTIFACTS=d, DATABASE_URL=f"sqlite:///{d}/t.db")
os.environ.pop("REDIS_URL", None)
from fastapi.testclient import TestClient
from app import train
from app.features import Store, build
from app.main import _normalize_db_url, _verify_password, app, bundle, demo_limiter, store
from app.stream import consume, local, produce

c = TestClient(app)

def token(u, p):
    return {"Authorization": "Bearer " + c.post("/login", json={"username": u, "password": p}).json()["token"]}

def test_health_score_duplicate_and_review():
    assert c.get("/health").json()["status"] == "ok"
    m = c.get("/model", headers=token("analyst", "b")).json()
    champ = m["champion"]
    assert m["metrics"][champ]["brier_calibrated"] < m["metrics"][champ]["brier_raw"]
    assert m["metrics"][champ]["ece_calibrated"] < m["metrics"][champ]["ece_raw"]
    assert 0 < m["thresholds"][champ]["review"] < m["thresholds"][champ]["block"] < 1
    e = {"id": uuid.uuid4().hex, "user_id": "U1", "amount": 100}
    r = c.post("/predict", json=e).json()
    assert 0 <= r["score"] <= 1 and 0 <= r["raw_score"] <= 1 and len(r["reasons"]) == 4
    assert r["expected_loss"] == round(r["score"] * 100, 2)
    assert c.post("/predict", json=e).json()["duplicate"]
    assert c.post(f"/review/{e['id']}/SAFE", headers=token("analyst", "b")).json()["review"] == "SAFE"

def test_security_promotion_and_validation():
    assert c.post("/promote").status_code in (401, 403)
    assert c.post("/promote", headers=token("analyst", "b")).status_code == 403
    assert c.post("/retrain").status_code in (401, 403)
    assert c.post("/retrain", headers=token("analyst", "b")).status_code == 403
    assert c.post("/promote", headers=token("admin", "a")).status_code == 200
    r = c.post("/predict", json={"id": uuid.uuid4().hex, "user_id": "U2", "amount": 250}).json()
    assert 0 <= r["score"] <= 1 and len(r["reasons"]) == 4
    assert c.post("/promote", headers=token("admin", "a")).status_code == 200
    assert c.post("/predict", json={"id": "x", "user_id": "u", "amount": -1}).status_code == 422

def test_drift_detects_foreign_shift():
    hdr = token("analyst", "b")
    assert "need 100 transactions" in c.get("/drift", headers=hdr).json()["status"]
    for _ in range(100):
        c.post("/predict", json={"id": uuid.uuid4().hex, "user_id": "U9", "amount": 500,
                                 "tx_type": "TRANSFER", "location": "RU", "balance": 600})
    res = c.get("/drift", headers=hdr).json()
    assert res["psi"]["is_foreign"] > 0.2
    assert "is_foreign" in res["drifted"]
    assert "score_psi" in res and isinstance(res["score_drifted"], bool)

def test_retrain_with_feedback_and_shadow_gate():
    adm = token("admin", "a")
    for idx in range(5):
        tx_id = uuid.uuid4().hex
        c.post("/predict", json={"id": tx_id, "user_id": f"FB{idx}", "amount": 900,
                                 "tx_type": "TRANSFER", "location": "RU", "balance": 950})
        c.post(f"/review/{tx_id}/FRAUD", headers=adm)
    res = c.post("/retrain?gate=false", headers=adm).json()
    assert res["status"] == "promoted" and res["feedback_samples"] >= 6
    orig_pr = bundle["metrics"][bundle["champion"]]["pr_auc"]
    bundle["metrics"][bundle["champion"]]["pr_auc"] = 0.999
    shadowed = c.post("/retrain", headers=adm).json()
    assert shadowed["status"] == "shadowed"
    assert shadowed["champion"] != shadowed["challenger"]
    bundle["metrics"][bundle["champion"]]["pr_auc"] = orig_pr
    assert c.get("/dlq", headers=adm).json()["count"] == 0
    assert c.post("/dlq/replay", headers=adm).status_code == 503

    class _MockDLQRedis:
        def __init__(self):
            self.dlq = [
                (b"1-0", {b"data": json.dumps({"id": "replayed-1", "user_id": "U7", "amount": 42}).encode(), b"error": b"err"}),
                (b"2-0", {b"data": b"bad-json", b"error": b"bad"}),
            ]
            self.requeued = []
        def xrevrange(self, stream, count=50):
            return list(reversed(self.dlq))[:count]
        def xrange(self, stream, count=20):
            return list(self.dlq)[:count]
        def xlen(self, stream):
            return len(self.dlq)
        def xadd(self, stream, fields, maxlen=None):
            self.requeued.append((stream, fields))
            return b"9-0"
        def xdel(self, stream, mid):
            self.dlq = [item for item in self.dlq if item[0] != mid]
            return 1

    orig_redis = store.redis
    store.redis = _MockDLQRedis()
    try:
        dlq = c.get("/dlq", headers=adm).json()
        assert dlq["count"] == 2 and len(dlq["entries"]) == 2
        rep = c.post("/dlq/replay", headers=adm).json()
        assert rep == {"replayed": 1, "skipped": 1}
        assert len(store.redis.requeued) == 1 and store.redis.xlen("tx:dlq") == 1
    finally:
        store.redis = orig_redis

class _FakeZSetRedis:
    def __init__(self):
        self.zsets = {}
    def pipeline(self):
        return _FakePipe(self)

class _FakePipe:
    def __init__(self, r):
        self.r, self.ops = r, []
    def zadd(self, key, mapping):
        z = self.r.zsets.setdefault(key, {})
        for m, score in mapping.items():
            z[m.encode() if isinstance(m, str) else m] = score
        self.ops.append(len(mapping))
        return self
    def zremrangebyscore(self, key, min_s, max_s):
        z = self.r.zsets.get(key, {})
        for k in [k for k, s in z.items() if min_s <= s <= max_s]:
            del z[k]
        self.ops.append(0)
        return self
    def zrangebyscore(self, key, min_s, max_s):
        z = self.r.zsets.get(key, {})
        self.ops.append([k for k, s in sorted(z.items(), key=lambda kv: kv[1]) if min_s <= s <= max_s])
        return self
    def expire(self, key, ttl):
        self.ops.append(True)
        return self
    def execute(self):
        return self.ops

def test_store_redis_matches_memory_on_identical_timestamps():
    mem_store, redis_store = Store(), Store(_FakeZSetRedis())
    for i in range(2):
        tx = {"id": f"tx-{i}", "user_id": "U_DUP", "amount": 75.0, "tx_type": "PAYMENT", "location": "IN", "balance": 1000.0}
        f_mem = build(tx, mem_store, 1_700_000_000.0)
        f_red = build(tx, redis_store, 1_700_000_000.0)
        assert f_mem == f_red
    assert f_red["count_1h"] == 2

class _FakeStreamRedis:
    def __init__(self, entries):
        self.entries = list(entries)
        self.pending = []
        self.acked = []
        self.dlq = []
    def ping(self):
        return True
    def xgroup_create(self, *a, **kw):
        return True
    def xreadgroup(self, group, consumer, streams, count=10, block=2000):
        key, last = next(iter(streams.items()))
        if last == "0":
            out = self.pending[:count]
            return [(key, out)] if out else []
        if not self.entries:
            return []
        batch = self.entries[:count]
        self.entries = self.entries[count:]
        self.pending.extend(batch)
        return [(key, batch)]
    def xack(self, stream, group, mid):
        self.acked.append(mid)
        self.pending = [item for item in self.pending if item[0] != mid]
        return 1
    def xadd(self, stream, fields, maxlen=None):
        if stream == "tx:dlq":
            self.dlq.append(fields)
        elif stream == "tx":
            self.entries.append(("p-0", fields))
        return "1-0"

class _FakeHTTP:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
    def get(self, url):
        return httpx.Response(200, request=httpx.Request("GET", url))
    def post(self, url, json=None, headers=None):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return httpx.Response(item.status_code, content=item.content, request=httpx.Request("POST", url))

def test_stream_consumer_retries_transient_and_dlqs_poison_pills():
    r = _FakeStreamRedis([
        ("1-0", {"data": "not-json"}),
        ("2-0", {"data": json.dumps({"id": "bad", "user_id": "U1", "amount": -5})}),
        ("3-0", {"data": json.dumps({"id": "ok", "user_id": "U1", "amount": 50})}),
    ])
    http = _FakeHTTP([
        httpx.Response(422, text="validation error"),
        httpx.ConnectError("booting"),
        httpx.Response(200, json={"id": "ok"}),
    ])
    consume(r=r, http=http, api_url="http://api:8000", max_iterations=2, sleep_fn=lambda _: None)
    assert r.acked == ["1-0", "2-0", "3-0"]
    assert len(r.dlq) == 2
    assert r.dlq[0]["error"].startswith("bad_payload")
    assert r.dlq[1]["error"].startswith("http_422")
    assert http.calls == 3

def test_stream_producer_emits_valid_events():
    r = _FakeStreamRedis([])
    produce(r=r, sleep_fn=lambda _: None, max_events=3)
    assert len(r.entries) == 3
    for _, fields in r.entries:
        ev = json.loads(fields["data"])
        assert ev["amount"] > 0 and ev["balance"] > 0 and ev["tx_type"] in {"PAYMENT", "TRANSFER"}

def test_stream_local_posts_to_api():
    posted = []
    class _LocalHTTP:
        def get(self, url):
            return httpx.Response(200, request=httpx.Request("GET", url))
        def post(self, url, json=None, headers=None):
            posted.append(json)
            return httpx.Response(200, json={"id": json["id"]}, request=httpx.Request("POST", url))
    local(http=_LocalHTTP(), api_url="http://127.0.0.1:8000", sleep_fn=lambda _: None, max_events=4, interval=0)
    assert len(posted) == 4 and all(ev["amount"] > 0 and ev["balance"] > 0 for ev in posted)

def test_stream_consumer_replays_pel_after_outage():
    r = _FakeStreamRedis([("4-0", {"data": json.dumps({"id": "later", "user_id": "U1", "amount": 50})})])
    http = _FakeHTTP([
        httpx.ConnectError("down-1"),
        httpx.ConnectError("down-2"),
        httpx.ConnectError("down-3"),
        httpx.Response(200, json={"id": "later"}),
    ])
    consume(r=r, http=http, api_url="http://api:8000", max_iterations=3, sleep_fn=lambda _: None)
    assert r.acked == ["4-0"]
    assert r.dlq == []
    assert r.pending == []
    assert http.calls == 4

def test_paysim_csv_loading_and_training():
    csv_path = os.path.join(d, "paysim.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"])
        for i in range(400):
            fraud = 1 if i % 10 == 0 else 0
            amt = 900.0 if fraud else 35.0
            bal = 920.0 if fraud else 3000.0
            w.writerow([i % 72 + 1, "TRANSFER" if fraud else "PAYMENT", amt, f"C{i % 60}",
                        bal, max(bal - amt, 0.0), f"M{i}", 0.0, amt, fraud, 0])
    res = train.train(save=False, dataset_path=csv_path, max_rows=0)
    assert res["dataset"] == "csv:paysim.csv" and res["rows"] == 400
    assert res["champion"] in {"xgboost", "lightgbm"}
    assert 0 < res["thresholds"][res["champion"]]["review"] < res["thresholds"][res["champion"]]["block"]

def test_predict_api_key_and_pbkdf2_password():
    salt = uuid.uuid4().hex
    digest = hashlib.pbkdf2_hmac("sha256", b"secret-pw", bytes.fromhex(salt), 1000).hex()
    stored = f"pbkdf2_sha256$1000${salt}${digest}"
    assert _verify_password("secret-pw", stored) and not _verify_password("wrong", stored)
    os.environ["PREDICT_API_KEY"] = "top-secret-key"
    try:
        ev = {"id": uuid.uuid4().hex, "user_id": "U99", "amount": 50}
        assert c.post("/predict", json=ev).status_code == 401
        assert c.post("/predict", json=ev, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/predict", json=ev, headers={"X-API-Key": "top-secret-key"}).status_code == 200
    finally:
        os.environ.pop("PREDICT_API_KEY", None)

def test_postgres_url_normalizes_to_psycopg2():
    from sqlalchemy import create_engine
    for raw in ("postgres://u:p@h/db", "postgresql://u:p@h/db"):
        url = _normalize_db_url(raw)
        assert url == "postgresql+psycopg2://u:p@h/db"
        assert create_engine(url).dialect.driver == "psycopg2"

def test_demo_mode_readonly_and_role_login():
    assert c.get("/health").json()["demo_mode"] is False
    assert c.post("/auth/demo/analyst").status_code == 403
    assert c.get("/transactions").status_code in (401, 403)
    assert c.get("/model").status_code in (401, 403)
    os.environ["DEMO_MODE"] = "1"
    try:
        assert c.get("/health").json()["demo_mode"] is True
        assert c.get("/transactions").status_code == 200
        assert c.get("/model").status_code == 200
        assert c.get("/drift").status_code == 200
        assert c.post("/promote").status_code in (401, 403)
        assert c.post("/auth/demo/superadmin").status_code == 400
        analyst_tok = c.post("/auth/demo/analyst").json()
        assert analyst_tok["role"] == "analyst"
        assert c.post("/promote", headers={"Authorization": f"Bearer {analyst_tok['token']}"}).status_code == 403
        tx_id = uuid.uuid4().hex
        c.post("/predict", json={"id": tx_id, "user_id": "UDEMO", "amount": 120})
        assert c.post(f"/review/{tx_id}/SAFE", headers={"Authorization": f"Bearer {analyst_tok['token']}"}).status_code == 200
        admin_tok = c.post("/auth/demo/admin").json()
        assert admin_tok["role"] == "admin"
        assert c.post("/promote", headers={"Authorization": f"Bearer {admin_tok['token']}"}).status_code == 200
        assert c.post("/promote", headers={"Authorization": f"Bearer {admin_tok['token']}"}).status_code == 200
    finally:
        demo_limiter.buckets.clear()
        os.environ.pop("DEMO_MODE", None)

def test_session_capabilities_and_rate_limiter():
    os.environ["DEMO_MODE"] = "1"
    demo_limiter.buckets.clear()
    try:
        s0 = c.get("/auth/session").json()
        assert s0["authenticated"] is False and s0["role"] == "viewer"
        assert s0["capabilities"]["can_review"] is False and s0["capabilities"]["can_promote"] is False

        d1 = c.post("/auth/demo/analyst").json()
        assert d1["is_demo"] is True and d1["jti"] and d1["exp"]
        s1 = c.get("/auth/session", headers={"Authorization": f"Bearer {d1['access_token']}"}).json()
        assert s1["authenticated"] is True and s1["role"] == "analyst" and s1["is_demo"] is True
        assert s1["capabilities"]["can_review"] is True and s1["capabilities"]["can_promote"] is False

        d2 = c.post("/auth/demo/admin").json()
        s2 = c.get("/auth/session", headers={"Authorization": f"Bearer {d2['access_token']}"}).json()
        assert s2["role"] == "admin" and s2["capabilities"]["can_promote"] is True and s2["capabilities"]["can_retrain"] is True

        for _ in range(8):
            assert c.post("/auth/demo/analyst").status_code == 200
        limited = c.post("/auth/demo/analyst")
        assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
    finally:
        demo_limiter.buckets.clear()
        os.environ.pop("DEMO_MODE", None)
