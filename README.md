# Risky Commit Predictor - an MLOps pipeline (COM774 CW2)

Predicts, **before a commit is merged**, whether it will introduce a bug, so a CI/CD
pipeline can route risky changes to extra review. Continues CW1 (dataset
selection and cleaning of ApacheJIT, 106,674 commits from 15 Apache projects).

```
 ApacheJIT (GitHub) --dvc import-url--> data/raw  (versioned by DVC, md5 98e1027...)
        |
   dvc repro:  prepare -> train -> evaluate -> monitor -> retrain -> model_card
               validate   3 MLflow   quality    PSI drift   champion/   governance
               clean      runs,      gate +     + label     challenger  report
               time split auto-pick  fairness   maturity    + registry
        |
   models/champion  --docker build-->  FastAPI image  --> nginx LB --> N replicas
                                                      --> GHCR --> cloud (optional)
   GitHub Actions: ci-cd.yml (test -> pipeline -> build/smoke test -> push -> deploy)
                   monitor.yml (weekly drift check -> retrain -> pull request)
```

## Quick start (Windows, PyCharm terminal)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

dvc repro                    # runs the whole pipeline (about 1 minute)
pytest -q                    # 27 tests: data, features, model, API
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
uvicorn serve.app:app --port 8000                     # http://127.0.0.1:8000/docs
```

macOS/Linux: activate with `source .venv/bin/activate`; everything else is the same.

### Containerised deployment (Docker Desktop)

```powershell
docker compose up --build                 # API behind nginx at http://localhost:8080
docker compose up --build --scale api=3   # 3 replicas, load-balanced
python scripts/load_test.py --url http://localhost:8080 --requests 2000 --concurrency 20 --label "3 replicas"
docker compose --profile tracking up      # also starts the MLflow UI on port 5000
```

## Pipeline stages (`dvc.yaml`, parameters in `params.yaml`)

| Stage | What it does | Output |
| --- | --- | --- |
| prepare | Validates raw data (schema, duplicates, negatives, impossible entropy, missing values), fixes 1,314 wrong years, removes apache/hadoop (unreliable labels), splits **by time**: train 2003-15, validation 2016, test 2017, production batches 2018 and 2019 | `data/processed/*.csv`, `reports/data_validation.json` |
| train | Three iterations, each an MLflow run: logistic regression baseline, gradient boosting, tuned gradient boosting. Threshold tuned on 2016. Best validation PR-AUC is selected automatically | `models/candidate`, `reports/train_iterations.json` |
| evaluate | Quality gate on 2017: minimum PR-AUC/ROC-AUC/recall, no regression vs champion, fairness across projects. If only fairness fails, per-project thresholds are switched on automatically and the gate re-runs. Passing models are registered in MLflow with the `champion` alias | `models/champion`, `reports/gate.json` |
| monitor | PSI data drift, prediction drift, performance and label maturity on each production batch; decides RETRAIN or HOLD | `reports/monitoring.json` |
| retrain | Champion vs challenger on the new batch; promotes only if better and it passes the same gate | `reports/retraining.json`, `reports/registry_log.csv` |
| model_card | Rebuilds the governance document from the run's outputs | `reports/model_card.md` |

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Score one commit: risk score, flag_for_review, risk level, threshold used, model version |
| `POST /predict/batch` | Score up to 1,000 commits in one call |
| `GET /health`, `GET /model` | Liveness and the deployed model's metadata |
| `GET /metrics` | Prometheus-style counters (requests, flag rate, latency) |
| `POST /reload` | Load a newly promoted champion without a restart |

Every prediction is logged to `logs/predictions.jsonl`; `python -m src.monitor --api-log` checks live traffic for drift.

## Data versioning

The raw data is a DVC import of the published dataset, so its source URL and
hash are recorded in `data/raw/apachejit_total.csv.dvc`. To share the data cache
through cloud storage, add a remote, e.g. `dvc remote add -d storage azure://<container>/dvc`
(or `s3://...`, `gs://...`) and `dvc push`.

## Repository layout

```
src/        pipeline stages (prepare, train, evaluate, monitor, retrain, model_card) + features, metrics
serve/      FastAPI scoring service
tests/      pytest suite (data validation, features, model behaviour, API)
scripts/    load test, CI summary
deploy/     nginx load-balancer config
.github/    CI/CD and scheduled monitoring workflows
reports/    metrics, gate results, drift reports, figures, model card (generated)
```

Dataset: Keshavarz, H. and Nagappan, M. (2022) ApacheJIT, MSR '22, CC BY 4.0, https://doi.org/10.5281/zenodo.5907001
