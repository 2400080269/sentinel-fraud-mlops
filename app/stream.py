"""python -m app.stream produce | consume | local"""
import json, os, random, sys, time, uuid
import httpx, redis

def _client():
    return redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"), decode_responses=True)

def _sample_event(user_id=None, bad=None):
    is_bad = random.random() < .1 if bad is None else bad
    return {
        "id": uuid.uuid4().hex[:10],
        "user_id": user_id or f"U{random.randint(1, 50)}",
        "amount": round(random.lognormvariate(7 if is_bad else 4.5, 1), 2),
        "tx_type": "TRANSFER" if is_bad else "PAYMENT",
        "location": "RU" if is_bad else "IN",
        "balance": round(random.lognormvariate(7.8, 1), 2),
    }

def _wait_redis(client):
    while True:
        try:
            client.ping()
            return
        except redis.RedisError:
            time.sleep(1)

def _wait_api(http, api_url):
    while True:
        try:
            if http.get(f"{api_url}/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)

def _predict_headers():
    key = os.getenv("PREDICT_API_KEY", "")
    return {"X-API-Key": key} if key else {}

def produce(r=None, sleep_fn=time.sleep, max_events=None):
    r = r or _client()
    _wait_redis(r)
    sent = 0
    while max_events is None or sent < max_events:
        r.xadd("tx", {"data": json.dumps(_sample_event())}, maxlen=10000)
        sent += 1
        sleep_fn(.5)

def local(http=None, api_url=None, sleep_fn=time.sleep, max_events=None, interval=None):
    """Stream synthetic events directly to FastAPI /predict when Redis is unavailable."""
    api_url = (api_url or os.getenv("API", "http://127.0.0.1:8000")).rstrip("/")
    delay = float(os.getenv("STREAM_INTERVAL", 1.5)) if interval is None else interval
    owns_http = http is None
    http = http or httpx.Client(timeout=5, trust_env=False)
    try:
        _wait_api(http, api_url)
        sent = 0
        while max_events is None or sent < max_events:
            bad = random.random() < .12
            uid = f"U{random.randint(1, 50)}"
            burst = random.randint(2, 3) if bad else 1
            for _ in range(burst):
                if max_events is not None and sent >= max_events:
                    break
                try:
                    http.post(f"{api_url}/predict", json=_sample_event(user_id=uid, bad=bad),
                              headers=_predict_headers()).raise_for_status()
                    sent += 1
                except httpx.HTTPError:
                    _wait_api(http, api_url)
                sleep_fn(delay if burst == 1 else min(delay, .25))
    finally:
        if owns_http:
            http.close()

def _send_dlq(r, fields, error):
    r.xadd("tx:dlq", {"data": fields.get("data", ""), "error": error}, maxlen=10000)

def consume(r=None, http=None, api_url=None, max_iterations=None, sleep_fn=time.sleep):
    r = r or _client()
    api_url = (api_url or os.getenv("API", "http://localhost:8000")).rstrip("/")
    _wait_redis(r)
    try:
        r.xgroup_create("tx", "scorers", id="0", mkstream=True)
    except redis.ResponseError:
        pass
    last = "0"  # first drain anything left unacknowledged
    owns_http = http is None
    http = http or httpx.Client(timeout=5)
    try:
        _wait_api(http, api_url)
        iters = 0
        while max_iterations is None or iters < max_iterations:
            iters += 1
            batch = r.xreadgroup("scorers", "w1", {"tx": last}, count=10, block=2000)
            entries = batch[0][1] if batch else []
            if not entries:
                last = ">"
                continue
            for mid, fields in entries:
                try:
                    payload = json.loads(fields["data"])
                except (KeyError, TypeError, json.JSONDecodeError) as ex:
                    _send_dlq(r, fields, f"bad_payload: {ex}")
                    r.xack("tx", "scorers", mid)
                    continue

                delivered = False
                for attempt in range(3):
                    try:
                        resp = http.post(f"{api_url}/predict", json=payload, headers=_predict_headers())
                        if 400 <= resp.status_code < 500:
                            _send_dlq(r, fields, f"http_{resp.status_code}: {resp.text[:200]}")
                            r.xack("tx", "scorers", mid)
                            delivered = True
                            break
                        resp.raise_for_status()
                        r.xack("tx", "scorers", mid)
                        delivered = True
                        break
                    except (httpx.RequestError, httpx.HTTPStatusError):
                        sleep_fn(.5 * (attempt + 1))

                if not delivered:
                    last = "0"  # leave unacked in PEL and wait for API recovery
                    _wait_api(http, api_url)
                    break
    finally:
        if owns_http:
            http.close()

if __name__ == "__main__":
    {"produce": produce, "consume": consume, "local": local}[sys.argv[1]]()
