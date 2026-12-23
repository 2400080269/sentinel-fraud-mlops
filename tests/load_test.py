"""Live endpoint verification and latency benchmark for SENTINEL."""
import argparse, concurrent.futures, json, os, pathlib, random, time, uuid
import httpx, numpy as np

def _load_env(env_path: pathlib.Path) -> dict[str, str]:
    vals = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
    return vals

def _payload() -> dict:
    bad = random.random() < 0.15
    return {
        "id": f"lt-{uuid.uuid4().hex[:10]}",
        "user_id": f"U{random.randint(1, 50)}",
        "amount": round(random.lognormvariate(6.8 if bad else 4.5, 1.0), 2),
        "tx_type": "TRANSFER" if bad else "PAYMENT",
        "location": "RU" if bad else "IN",
        "balance": round(random.lognormvariate(7.8, 1.0), 2),
    }

def verify_endpoints(url: str, admin_pw: str, api_key: str = "") -> dict:
    key_hdr = {"X-API-Key": api_key} if api_key else {}
    with httpx.Client(base_url=url, trust_env=False, timeout=10) as client:
        assert client.get("/").status_code == 200
        assert client.get("/docs").status_code == 200
        health = client.get("/health").json()
        tok = client.post("/login", json={"username": "admin", "password": admin_pw}).json()["token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        model = client.get("/model", headers=hdr).json()
        txs = client.get("/transactions?limit=10", headers=hdr).json()
        sample_id = (txs[0]["id"] if txs else None) or client.post(
            "/predict", json=_payload(), headers=key_hdr
        ).json()["id"]
        rev = client.post(f"/review/{sample_id}/SAFE", headers=hdr).json()
        drift = client.get("/drift", headers=hdr).json()
        metrics_ok = "sentinel_scored_total" in client.get("/metrics").text
    return {
        "health": health,
        "champion": model["champion"],
        "challenger": model["challenger"],
        "reviewed_id": rev["id"],
        "drift_keys": list(drift.get("psi", {}).keys()) if "psi" in drift else drift.get("status"),
        "drifted": drift.get("drifted", []),
        "score_psi": drift.get("score_psi"),
        "prometheus_metrics_ok": metrics_ok,
    }

def run_load(url: str, n: int, concurrency: int, api_key: str = "") -> dict:
    latencies_ms, errors = [], 0
    key_hdr = {"X-API-Key": api_key} if api_key else {}
    def worker(count: int) -> tuple[list[float], int]:
        times, errs = [], 0
        with httpx.Client(base_url=url, trust_env=False, timeout=10) as client:
            for _ in range(count):
                t0 = time.perf_counter()
                try:
                    r = client.post("/predict", json=_payload(), headers=key_hdr)
                    r.raise_for_status()
                    times.append((time.perf_counter() - t0) * 1000.0)
                except Exception:
                    errs += 1
        return times, errs

    per_worker = [n // concurrency + (1 if i < n % concurrency else 0) for i in range(concurrency)]
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for times, errs in pool.map(worker, [c for c in per_worker if c > 0]):
            latencies_ms.extend(times)
            errors += errs
    elapsed = time.perf_counter() - t_start
    arr = np.array(latencies_ms, dtype=float)
    return {
        "requests": n,
        "concurrency": concurrency,
        "errors": errors,
        "elapsed_s": round(elapsed, 2),
        "throughput_rps": round(len(arr) / max(elapsed, 1e-6), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 2) if len(arr) else None,
        "p95_ms": round(float(np.percentile(arr, 95)), 2) if len(arr) else None,
        "p99_ms": round(float(np.percentile(arr, 99)), 2) if len(arr) else None,
        "mean_ms": round(float(arr.mean()), 2) if len(arr) else None,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.getenv("API", "http://127.0.0.1:8000"))
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()
    env = _load_env(pathlib.Path(__file__).resolve().parents[1] / ".env")
    admin_pw = os.getenv("ADMIN_PASSWORD") or env.get("ADMIN_PASSWORD", "")
    api_key = os.getenv("PREDICT_API_KEY") or env.get("PREDICT_API_KEY", "")
    bench = run_load(args.url, args.requests, args.concurrency, api_key=api_key)
    checks = verify_endpoints(args.url, admin_pw, api_key=api_key)
    print(json.dumps({"benchmark": bench, "checks": checks}, indent=2))

if __name__ == "__main__":
    main()
