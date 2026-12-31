# SensorGuard — Industrial Sensor Anomaly Detection

[![CI](https://github.com/hardiksakpal6/sensorguard/actions/workflows/ci.yml/badge.svg)](https://github.com/hardiksakpal6/sensorguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-autoencoder-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end anomaly detection system for industrial process monitoring:
**real sensor data → feature engineering → ensemble model → REST API → Docker → monitoring dashboard**,
with experiment tracking, tests and CI.

It flagged **all 4 labelled incidents** in a real industrial machine's
temperature history. For the final failure, the first alert came about 13 hours
before the labelled time. It also raises false alarms: 205 of its 364 flags fall
outside the labelled windows.

![SensorGuard dashboard](docs/dashboard.png)

<sub>Blue: sensor trend. Red bands: documented incidents (ground truth). Red dots: points the model flagged. Bottom: ensemble anomaly score.</sub>

---

## The problem

A temperature sensor on an internal component of a large industrial machine
reports every 5 minutes. The goal is to flag abnormal behaviour early enough to
act on, without flooding operators with false alarms.

The realistic constraint: **failures are rare and labelled failure data is
scarce.** So the models are trained only on periods known to be *normal*
operation — the same way you'd deploy a monitor on a new asset with almost no
failure history.

## Results

Evaluated against the 4 ground-truth incident windows published with the dataset.

| Metric | Value | Meaning |
|---|---|---|
| **Incident window recall** | **100 %** (4/4) | Every real incident had at least one flagged point inside it |
| Ensemble ROC-AUC | 0.870 | Overall ranking quality, normal vs. anomalous points |
| Isolation Forest ROC-AUC | 0.870 | |
| Autoencoder ROC-AUC | 0.851 | |
| Point precision | 43.7 % | Share of flagged points that fall inside an incident window |
| Point recall | 7.0 % | Share of incident-window points that were flagged |
| Flag rate | 1.6 % | 364 of 22,695 readings |

**Why point recall is low, and why that's fine:** the labelled windows span up
to two days each, covering the slow lead-up and recovery, while only the acute
part of each event looks abnormal in the signal. Operationally the question is
*"did we catch the event?"* — incident window recall answers that, and it is 100 %.

## Architecture

```mermaid
flowchart LR
    A[Raw reading<br/>5-min cadence] --> B[Feature engineering<br/>15 features]
    B --> C[Isolation Forest<br/>scikit-learn]
    B --> D[Autoencoder<br/>PyTorch 15→10→4→10→15]
    C --> E[Ensemble score<br/>mean of both, 0–1]
    D --> E
    E --> F{score ≥ threshold?}
    F -->|yes| G[Flag / alert]
    F -->|no| H[Normal]
```

**Features** (`src/features.py`) — one raw channel becomes a 15-dimensional
condition-monitoring view: rolling mean and standard deviation over 1 h, 3 h
and 12 h; first difference and 1 h difference; 1 h percent change; deviation
from the 12 h baseline; and sine/cosine encodings of hour-of-day and
day-of-week.

**Models** (`src/train.py`)
- *Isolation Forest* isolates points that are easy to separate from the bulk of
  normal data — strong on sharp multivariate outliers.
- *Autoencoder* learns to reconstruct normal behaviour; high reconstruction
  error means "this doesn't look like normal" — sensitive to subtler drift
  across correlated features.
- Both scores are min–max scaled and averaged. The **threshold is the 99th
  percentile of scores on normal data**, so it is set without ever looking at
  the anomalies.

**Serving** (`api/main.py`) — FastAPI loads the artifacts once at startup,
recomputes the same features for each request window, and returns a per-point
score and flag.

**Tracking** — every training run logs parameters, the autoencoder loss curve
and evaluation metrics to MLflow.

## Quick start

Requires **Python 3.12+**.

```bash
git clone https://github.com/hardiksakpal6/sensorguard.git
cd sensorguard

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6"   # CPU build, much smaller
pip install -r requirements-dev.txt
```

**Run the tests**

```bash
pytest -q
```

**Retrain from scratch** (reproduces the numbers above)

```bash
python src/train.py
python src/build_dashboard.py
mlflow ui --backend-store-uri sqlite:///mlflow.db    # optional: browse the run at http://localhost:5000
```

**Serve the API**

```bash
uvicorn api.main:app --reload
# interactive docs: http://localhost:8000/docs
```

**Or run it in Docker**

```bash
docker compose up --build
```

**View the dashboard:** open `dashboard/index.html` in a browser (works offline —
Chart.js is bundled in `dashboard/vendor/`). It's a static snapshot of the last
training run.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/model_info` | Feature list, thresholds, training metrics |
| POST | `/score` | Score a window of readings |

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "sensor_id": "unit-07-temp",
    "readings": [
      {"timestamp": "2014-02-09T11:50:00", "value": 35.6},
      {"timestamp": "2014-02-09T11:55:00", "value": 44.0},
      {"timestamp": "2014-02-09T12:00:00", "value": 53.1}
    ]
  }'
```

Each result contains `if_score`, `ae_score`, `ensemble_score` and `flagged`.
Send about **12 hours of preceding history** (≈144 readings) with each request
so the rolling features match training; the test suite checks that they match
exactly when enough history is supplied.

## Project structure

```
sensorguard/
├── api/main.py                FastAPI service
├── src/
│   ├── paths.py               repo-relative paths
│   ├── features.py            feature engineering
│   ├── labels.py              ground-truth incident windows → labels
│   ├── train.py               train, evaluate, log to MLflow, save artifacts
│   └── build_dashboard.py     regenerate dashboard data
├── models/                    trained artifacts (scaler, models, thresholds, metrics)
├── data/                      NAB data + scored output (see data/README.md)
├── dashboard/                 static monitoring dashboard
├── tests/test_pipeline.py     feature, label and API tests
├── docs/                      screenshots
├── .github/workflows/ci.yml   tests + Docker build/health check
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```

## Engineering notes

**A silent serving bug, caught.** The first API version min–max scaled each new
raw score using bounds taken from the *already-normalised* training scores.
Nothing crashed — every prediction was just quietly wrong (a normal window was
being flagged). It was found by comparing API output against the offline
scores for the same timestamps. The fix: save the *raw* score bounds at training
time (`models/raw_score_bounds.json`) and scale against those. A regression
test now checks that serving-time features match training-time features exactly.

**Train/serve parity.** The API imports the same `engineer_features` function
used in training, so the two can't drift apart.

**Pinned versions.** scikit-learn and joblib are pinned exactly because the
saved models are only guaranteed to load with the version that wrote them.

## Limitations and next steps

- **Stateless requests.** Clients must send recent history with every call. In
  production, rolling features would live in streaming state (e.g. Redis or a
  feature store) per sensor.
- **Single channel.** The public labelled dataset has one sensor. The pipeline
  generalises directly to multivariate input (temperature + vibration + current).
- **Static threshold.** A fixed 99th-percentile cutoff will drift with seasonal
  operating changes; an adaptive or periodically recalibrated threshold would
  fix that.
- **No alert delivery or retraining loop** yet — the next step would be a
  webhook/e-mail alert on flags, scheduled retraining and input-drift monitoring.

## Data and license

Data: [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) —
`realKnownCause/machine_temperature_system_failure.csv`, included unmodified
under NAB's AGPL-3.0 license (details in [data/README.md](data/README.md)).
Code: [MIT](LICENSE). Bundled third-party: [Chart.js](https://www.chartjs.org) (MIT, `dashboard/vendor/`).

## Author

**Hardik Ravindra Sakpal** — AI/ML Engineer, Braunschweig
[GitHub](https://github.com/hardiksakpal6) · [LinkedIn](https://www.linkedin.com/in/hardikrsakpal) · [Portfolio](https://hardiksakpal6.github.io)
