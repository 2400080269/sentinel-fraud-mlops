"""One feature definition shared by training and serving (no skew)."""
import json, math, uuid

FEATURES = ["amount", "log_amount", "count_5m", "count_1h", "avg_1h", "ratio_to_avg",
            "is_night", "is_risky_type", "is_foreign", "drain_ratio"]

class Store:
    """1-hour history per user: Redis in production, a dict in training and tests."""
    def __init__(self, redis=None):
        self.redis, self.mem = redis, {}

    @staticmethod
    def _redis_key(user):
        return f"u:{user}"

    @staticmethod
    def _redis_member(ts, amount, tx_id=None):
        return json.dumps([ts, amount, tx_id or uuid.uuid4().hex[:8]])

    def _redis_history(self, user, ts, amount, tx_id=None):
        assert self.redis is not None, "Redis store is not configured"
        key = self._redis_key(user)
        member = self._redis_member(ts, amount, tx_id)
        p = self.redis.pipeline()
        p.zadd(key, {member: ts})
        p.zremrangebyscore(key, 0, ts - 3600)
        p.zrangebyscore(key, ts - 3600, ts)
        p.expire(key, 3600)
        return [json.loads(x)[:2] for x in p.execute()[2]]

    def history(self, user, ts, amount, tx_id=None):
        if self.redis:
            return self._redis_history(user, ts, amount, tx_id)
        h = [x for x in self.mem.get(user, []) if x[0] >= ts - 3600] + [(ts, amount)]
        self.mem[user] = h
        return [x for x in h if x[0] <= ts]

def build(tx, store, ts):
    a = tx["amount"]
    h = store.history(tx["user_id"], ts, a, tx.get("id"))
    avg = sum(v for _, v in h) / len(h)
    hour = int(ts // 3600 % 24)
    return dict(zip(FEATURES, [
        a, math.log1p(a), sum(t >= ts - 300 for t, _ in h), len(h), avg, a / max(avg, 1),
        float(hour < 6), float(tx["tx_type"] in {"TRANSFER", "CASH_OUT"}),
        float(tx["location"] != "IN"), min(a / max(tx["balance"], 1), 1)]))
