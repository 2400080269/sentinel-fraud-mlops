import argparse, csv, json, os, time
from datetime import datetime, timezone
import joblib, numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve
from xgboost import XGBClassifier
from .features import FEATURES, Store, build

DIR = os.getenv("ARTIFACTS", "artifacts")
DATASET_PATH = os.getenv("DATASET_PATH", "")
MAX_ROWS = int(os.getenv("MAX_ROWS", 200000))
REVIEW_COST = float(os.getenv("REVIEW_COST", 12.0))
BLOCK_FP_COST = float(os.getenv("BLOCK_FP_COST", 150.0))
MAX_BLOCK_FPR = float(os.getenv("MAX_BLOCK_FPR", 0.01))
MAX_REVIEW_RATE = float(os.getenv("MAX_REVIEW_RATE", 0.08))
FEEDBACK_WEIGHT = float(os.getenv("FEEDBACK_WEIGHT", 4.0))

def load_dataset(path: str, max_rows: int = MAX_ROWS):
    """Load PaySim or SENTINEL CSV chronologically into model event dicts."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if max_rows > 0 and idx >= max_rows:
                break
            ts = float(row["ts"]) if "ts" in row else 1_700_000_000.0 + float(row["step"]) * 3600.0
            amount = max(float(row["amount"]), 0.01)
            out.append({
                "ts": ts,
                "user_id": row.get("user_id") or row["nameOrig"],
                "fraud": int(row["fraud"] if "fraud" in row else row["isFraud"]),
                "amount": amount,
                "tx_type": row.get("tx_type") or row["type"],
                "location": row.get("location") or "IN",
                "balance": max(float(row["balance"] if "balance" in row else row["oldbalanceOrg"]), 0.0),
            })
    return sorted(out, key=lambda e: e["ts"])

def simulate(n=20000, seed=42):
    """Synthetic 30-day stream: overlapping classes, fraud arrives in bursts."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        fraud = rng.random() < 0.004
        user, ts = f"U{rng.integers(600)}", 1_700_000_000 + rng.uniform(0, 30 * 86400)
        for _ in range(int(rng.integers(2, 8)) if fraud else 1):
            ts += rng.exponential(90) if fraud else 0
            risky = rng.random() < (0.6 if fraud else 0.12)
            out.append(dict(ts=ts, user_id=user, fraud=int(fraud),
                amount=float(rng.lognormal(6 if fraud else 4.5, 1.2)),
                tx_type="TRANSFER" if risky else "PAYMENT",
                location="RU" if rng.random() < (0.3 if fraud else 0.06) else "IN",
                balance=float(rng.lognormal(7.8, 1))))
    return sorted(out, key=lambda e: e["ts"])

def _ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform probability bins."""
    edges, total = np.linspace(0.0, 1.0, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if mask.any():
            total += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return round(total, 4)

def _tier_cost(y_true: np.ndarray, y_prob: np.ndarray, amounts: np.ndarray,
               t_review: float, t_block: float, review_cost: float, block_fp_cost: float) -> float:
    blk = y_prob >= t_block
    rev = (y_prob >= t_review) & (~blk)
    appv = y_prob < t_review
    return float(
        amounts[appv & (y_true == 1)].sum()
        + 0.1 * amounts[rev & (y_true == 1)].sum()
        + review_cost * rev.sum()
        + block_fp_cost * (blk & (y_true == 0)).sum()
    )

def _optimize_thresholds(y_true: np.ndarray, y_prob: np.ndarray, amounts: np.ndarray,
                         review_cost: float = REVIEW_COST, block_fp_cost: float = BLOCK_FP_COST,
                         max_block_fpr: float = MAX_BLOCK_FPR, max_review_rate: float = MAX_REVIEW_RATE):
    """Find (review, block) probability thresholds minimizing expected fraud + friction cost."""
    neg = max(int((y_true == 0).sum()), 1)
    best_r, best_b, best_cost = 0.25, 0.65, float("inf")
    for tb in np.linspace(0.20, 0.90, 36):
        blk = y_prob >= tb
        if ((blk) & (y_true == 0)).sum() / neg > max_block_fpr:
            continue
        for tr in np.linspace(0.03, tb - 0.10, 25):
            rev = (y_prob >= tr) & (~blk)
            if rev.mean() > max_review_rate:
                continue
            cost = _tier_cost(y_true, y_prob, amounts, tr, tb, review_cost, block_fp_cost)
            if cost < best_cost:
                best_r, best_b, best_cost = float(tr), float(tb), cost
    if best_cost == float("inf"):
        best_cost = _tier_cost(y_true, y_prob, amounts, best_r, best_b, review_cost, block_fp_cost)
    baseline = max(float(amounts[y_true == 1].sum()), 1.0)
    return {"review": round(best_r, 3), "block": round(best_b, 3),
            "val_cost_savings": round(1.0 - best_cost / baseline, 3)}

def _prepare_splits(X: np.ndarray, y: np.ndarray, amounts: np.ndarray, feedback=None):
    i1, i2, i3 = int(len(X) * .6), int(len(X) * .75), int(len(X) * .85)
    X_tr, y_tr, w_tr = X[:i1], y[:i1], np.ones(i1, dtype=np.float32)
    X_cal, y_cal = X[i1:i2], y[i1:i2]
    X_val, y_val, amt_val = X[i2:i3], y[i2:i3], amounts[i2:i3]
    X_te, y_te, amt_te = X[i3:], y[i3:], amounts[i3:]
    fb_count = 0
    if feedback is not None and len(feedback[0]) > 0:
        X_fb = np.asarray(feedback[0], dtype=np.float32)
        y_fb = np.asarray(feedback[1], dtype=np.int64)
        amt_fb = X_fb[:, 0]
        fb_count = len(X_fb)
        if fb_count < 10:
            X_tr = np.vstack([X_tr, X_fb])
            y_tr = np.concatenate([y_tr, y_fb])
            w_tr = np.concatenate([w_tr, np.full(fb_count, FEEDBACK_WEIGHT, dtype=np.float32)])
        else:
            k1, k2 = int(fb_count * .7), int(fb_count * .85)
            X_tr = np.vstack([X_tr, X_fb[:k1]])
            y_tr = np.concatenate([y_tr, y_fb[:k1]])
            w_tr = np.concatenate([w_tr, np.full(k1, FEEDBACK_WEIGHT, dtype=np.float32)])
            X_val = np.vstack([X_val, X_fb[k1:k2]])
            y_val = np.concatenate([y_val, y_fb[k1:k2]])
            amt_val = np.concatenate([amt_val, amt_fb[k1:k2]])
            X_te = np.vstack([X_te, X_fb[k2:]])
            y_te = np.concatenate([y_te, y_fb[k2:]])
            amt_te = np.concatenate([amt_te, amt_fb[k2:]])
    return (X_tr, y_tr, w_tr), (X_cal, y_cal), (X_val, y_val, amt_val), (X_te, y_te, amt_te), fb_count

def train(feedback=None, save: bool = True, dataset_path: str | None = None, max_rows: int = MAX_ROWS):
    os.makedirs(DIR, exist_ok=True)
    src_path = dataset_path if dataset_path is not None else DATASET_PATH
    if src_path:
        events = load_dataset(src_path, max_rows=max_rows)
        dataset_name = f"csv:{os.path.basename(src_path)}"
    else:
        events = simulate()
        dataset_name = "synthetic"
    store = Store()
    X = np.array([list(build(e, store, e["ts"]).values()) for e in events], dtype=np.float32)
    y = np.array([e["fraud"] for e in events], dtype=np.int64)
    amounts = np.array([e["amount"] for e in events], dtype=np.float32)
    (X_tr, y_tr, w_tr), (X_cal, y_cal), (X_val, y_val, amt_val), (X_te, y_te, amt_te), fb_count = (
        _prepare_splits(X, y, amounts, feedback)
    )
    pos_weight = float((y_tr == 0).sum() / max(int(y_tr.sum()), 1))
    args = dict(n_estimators=150, max_depth=4, learning_rate=.05, random_state=42, scale_pos_weight=pos_weight)
    models = {"xgboost": XGBClassifier(**args), "lightgbm": LGBMClassifier(verbose=-1, **args)}
    calibrators, thresholds, metrics, val_scores = {}, {}, {}, {}
    val_probs = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr, sample_weight=w_tr)
        if len(np.unique(y_cal)) >= 2:
            cal = CalibratedClassifierCV(FrozenEstimator(m), method="sigmoid").fit(X_cal, y_cal)
        else:
            cal = FrozenEstimator(m)
        calibrators[name] = cal
        p_val = cal.predict_proba(X_val)[:, 1]
        val_probs[name] = p_val
        val_scores[name] = float(average_precision_score(y_val, p_val)) if y_val.sum() > 0 else 0.0
        thr = _optimize_thresholds(y_val, p_val, amt_val)
        thresholds[name] = {"review": thr["review"], "block": thr["block"]}
        p_raw = m.predict_proba(X_te)[:, 1]
        p_cal = cal.predict_proba(X_te)[:, 1]
        if len(np.unique(y_te)) >= 2:
            fpr, tpr, _ = roc_curve(y_te, p_cal)
            pr_auc = round(float(average_precision_score(y_te, p_cal)), 3)
            rec_1pct = round(float(tpr[fpr <= .01][-1]), 3)
        else:
            pr_auc, rec_1pct = 0.0, 0.0
        test_cost = _tier_cost(y_te, p_cal, amt_te, thr["review"], thr["block"], REVIEW_COST, BLOCK_FP_COST)
        base_cost = max(float(amt_te[y_te == 1].sum()), 1.0)
        blk = p_cal >= thr["block"]
        rev = (p_cal >= thr["review"]) & (~blk)
        metrics[name] = {
            "pr_auc": pr_auc,
            "recall_at_1pct_fpr": rec_1pct,
            "brier_raw": round(float(brier_score_loss(y_te, p_raw)), 4),
            "brier_calibrated": round(float(brier_score_loss(y_te, p_cal)), 4),
            "ece_raw": _ece(y_te, p_raw),
            "ece_calibrated": _ece(y_te, p_cal),
            "cost_savings_pct": round(100.0 * (1.0 - test_cost / base_cost), 1),
            "block_fpr": round(float(((blk) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1)), 4),
            "review_rate": round(float(rev.mean()), 4),
        }
    champ, chall = sorted(val_scores, key=val_scores.get, reverse=True)
    result = {
        "models": models,
        "calibrators": calibrators,
        "thresholds": thresholds,
        "champion": champ,
        "challenger": chall,
        "metrics": metrics,
        "reference": X_tr,
        "ref_scores": val_probs[champ].astype(np.float32),
        "dataset": dataset_name,
        "rows": int(len(X)),
        "version": int(time.time()),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feedback_samples": fb_count,
        "cost_config": {"review_cost": REVIEW_COST, "block_fp_cost": BLOCK_FP_COST,
                        "max_block_fpr": MAX_BLOCK_FPR, "max_review_rate": MAX_REVIEW_RATE},
    }
    if save:
        joblib.dump(result, f"{DIR}/bundle.joblib")
        print(json.dumps({"dataset": dataset_name, "rows": len(X), "metrics": metrics,
                          "thresholds": thresholds, "champion": champ}, indent=2))
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train SENTINEL fraud models")
    p.add_argument("--dataset", default=None, help="Path to PaySim or SENTINEL CSV file")
    p.add_argument("--max-rows", type=int, default=MAX_ROWS, help="Max rows to load (0 = all)")
    args = p.parse_args()
    train(dataset_path=args.dataset, max_rows=args.max_rows)
