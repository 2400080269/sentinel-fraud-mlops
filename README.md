# SENTINEL — Real-Time Fraud Detection & MLOps Platform

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://sentinel-fraud.onrender.com)
[![API Docs](https://img.shields.io/badge/Swagger-API_Docs-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://sentinel-fraud.onrender.com/docs)

> **Note:** Hosted on Render's free tier—the first request after inactivity may take ~50 seconds to spin up.

An end-to-end streaming fraud detection and MLOps system built with **FastAPI, Redis Streams, PostgreSQL, XGBoost/LightGBM, TreeSHAP, and Prometheus**. Designed to eliminate training-serving skew, score live transactions at ~89 ms median latency, and support human-in-the-loop model governance.

---

## Architecture

```text
Live Events ─► Redis Streams ─► Stream Consumer ─(Malformed / 4xx)─► Dead-Letter Queue (Replayable)
                                      │
                                      ▼
                     FastAPI Scoring Engine (Shared Online/Offline Features)
                       ├── LightGBM / XGBoost (Platt-Calibrated Probabilities)
                       ├── Cost-Based 3-Tier Thresholds (APPROVE / REVIEW / BLOCK)
                       ├── TreeSHAP Per-Transaction Risk Reasons
                       └── Shadow Gate & Human-in-the-Loop Retraining
                                      │
                     ┌────────────────┼────────────────┐
                     ▼                ▼                ▼
                PostgreSQL    Analyst Dashboard    Prometheus
             (Audit & Reviews)  (JWT + RBAC)       (/metrics)
```

---

## Key Engineering Highlights

- **Zero Training-Serving Skew:** Shared online/offline feature pipeline ([`app/features.py`](app/features.py)) with 4-way chronological time-split evaluation and Platt scaling probability calibration.
- **Explainable & Cost-Optimal Decisions:** Jointly optimized 3-tier thresholds (`APPROVE` / `REVIEW` / `BLOCK`) minimizing expected fraud loss + review/false-block friction, backed by exact TreeSHAP attributions for every transaction.
- **Closed-Loop MLOps:** Human-in-the-loop analyst review workflow feeding into shadow-gated retraining (`POST /retrain`), plus automated feature and prediction-score PSI drift monitoring (`GET /drift`).
- **Production Hardening:** JWT role-based access (`admin`, `analyst`), optional `DEMO_MODE=1` public read-only mode with short-lived (20m) scoped demo JWTs, `/auth/session` capability discovery, per-IP token bucket rate limiting (`429` + `Retry-After`), optional constant-time `X-API-Key` protection on `/predict`, PBKDF2 password support, dead-letter queue (`tx:dlq`) inspection and replay, Prometheus `/metrics`, and automated CI testing.

---

## Verified Benchmarks

Measured locally via `python tests/load_test.py --requests 100 --concurrency 4` against the live FastAPI + LightGBM champion service, plus chronological holdout evaluation on synthetic stream data:

| Metric | Measured Result |
| --- | --- |
| Champion Model | LightGBM (Platt-calibrated) |
| PR-AUC (Holdout) | `0.841` (`0.818` XGBoost) |
| Recall @ 1% FPR | `0.82` |
| Calibration (Brier Raw → Cal.) | `0.0254` → `0.0048` (`ECE 0.0017`) |
| Cost Savings vs. No-Model Baseline | `82.2%` (`0.14%` block FPR) |
| Serving Throughput | `32.1 req/s` |
| P50 Latency | `88.58 ms` |
| P95 Latency | `124.74 ms` |
| P99 Latency | `141.47 ms` |
| Load Test Error Rate | `0%` (`100/100` succeeded) |
| Automated Tests | `14/14` pytest passing |

---

## Quick Start

### Option 1: Local (Windows / PowerShell, No Docker)

```powershell
.\run_local.ps1
```

- **Analyst Dashboard:** `http://localhost:8000` (users: `admin` or `analyst`, passwords in `.env`)
- **Swagger API Docs:** `http://localhost:8000/docs`
- **Prometheus Metrics:** `http://localhost:8000/metrics`

### Option 2: Docker Compose (Full Redis Streams + PostgreSQL Stack)

```bash
cp .env.example .env   # update default passwords and JWT_SECRET before running
docker compose up --build
```

---

## Train on Real Kaggle PaySim Dataset

Download `PS_20174392719_1491204439457_log.csv` from [Kaggle (`ntnu-testimon/paysim1`)](https://www.kaggle.com/datasets/ntnu-testimon/paysim1) into `data/`, then run:

```bash
python -m app.train --dataset data/PS_20174392719_1491204439457_log.csv --max-rows 200000
```

*(Pass `--max-rows 0` to train on all 6.3M rows.)*

---

## Public Deployment

- **Render (Blueprint):** Push this repo to GitHub → **New Blueprint** → select [`render.yaml`](render.yaml). Auto-provisions PostgreSQL, secrets, and `LOCAL_STREAM=1` live demo events.
- **Fly.io:** Deploy using [`fly.toml`](fly.toml):

```bash
fly launch --copy-config
fly secrets set JWT_SECRET=... ADMIN_PASSWORD=... ANALYST_PASSWORD=...
```

---

## Testing & Load Benchmarking

```bash
python -m pytest -v
python tests/load_test.py --requests 100 --concurrency 4
```

---

## Known Limitations & Design Trade-offs

- **Demo Auth Default:** If `PREDICT_API_KEY` is unset, `/predict` remains open for local demos; set `PREDICT_API_KEY` in production to enforce `X-API-Key` validation.
- **Single-Worker Model State:** Run a single API worker process so in-place model promotion and retraining immediately update the active process. Multi-worker scaling would require an external model registry poll or Redis pub/sub reload signal.
