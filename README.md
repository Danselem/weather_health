# Weather-Health MLOps

[![CI](https://github.com/Danselem/weather_health/actions/workflows/ci.yml/badge.svg)](https://github.com/Danselem/weather_health/actions/workflows/ci.yml)
[![Deployment](https://img.shields.io/badge/Cloud%20Run-deployed%20%26%20retired-9AA0A6)](#deployed-demo-retired)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end MLOps platform, demonstrated on a deliberately easy model: data
versioning, a reproducible training pipeline, a champion promotion contract,
containerized serving, prediction logging, a drift gate with a low-sample
guard, and a retrain loop that cannot ship without a human.

The task is 11-class weather/symptom disease classification. The model is a
**stand-in** — the dataset is synthetic and symptom-driven, so its accuracy
measures dataset construction, not modelling skill. The loop around the model
is the artifact. Jump to [The model is a stand-in](#the-model-is-a-stand-in).

**Deployment:** Cloud Run + Cloud SQL, deployed and later retired. See
[Deployed demo](#deployed-demo-retired) for the record and
[docs/SCREENSHOTS.md](docs/SCREENSHOTS.md) for the evidence.

**Walkthrough:** [demo.mp4](https://github.com/Danselem/weather_health/releases/download/v1.0.1/demo.mp4)

The deployment ran a Cloud Run service writing predictions to a managed Cloud
SQL Postgres instance through the Cloud Run Cloud SQL connector, capped at five
instances, with a daily Cloud Run Job reading the same store.

**Author:** Daniel Egbo ([@Danselem](https://github.com/Danselem))

> **Why synthetic data?** Because it makes drift injectable. A deterministic
> label function lets the demo produce a controlled distribution shift on
> demand, which is exactly what a drift gate needs in order to be shown
> failing and then recovering. Real data does not give you that control. The
> cost is that no accuracy number here is evidence of predictive skill.

---

## The loop

```text
dvc repro → quality gate → @champion → container → /predict
   → prediction log → Evidently drift → gate → guarded retrain (human merges)
```

Three properties carry the project, and each is exercised rather than asserted:

1. **A deployment never promotes itself.** Training registers a run; promotion
   is an explicit `@champion` alias move; the deploy step reads that alias.
   Nothing in the training path can reach production on its own.
2. **The drift gate distinguishes drift from thin data.** A window under 300
   rows returns `insufficient_data` and alerts nobody. A real shift is judged
   on dataset drift share, not on any single noisy column.
3. **Retraining cannot ship without a human.** Repeated drift opens a retrain
   PR that trains, evaluates, and passes the quality gate — then stops. A
   person merges and deploys.

---

## The model is a stand-in

The dataset is deterministic by construction: every cleaned feature combination
maps to exactly one label. Accuracy is therefore close to tautological, and the
ablation shows why:

| Feature set | Accuracy | Macro F1 |
|---|---:|---:|
| Weather only | 0.3761 | 0.2294 |
| Symptoms only | 0.9870 | 0.9880 |
| Full | 0.9799 | 0.9788 |

Weather contributes nothing, and symptoms alone beat the full feature set — so
the model learns symptom lookup, not weather-driven disease.

For completeness: held-out test accuracy 0.9789, macro F1 0.9793, 5-fold CV
0.9794 ± 0.0035. Those numbers are reported, not claimed.

What survives the ablation is methodology: a test set scored exactly once,
cross-validated confidence intervals, calibration, and slice reporting —
documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and
[docs/DATA_CARD.md](docs/DATA_CARD.md). A real weather→disease claim needs
incidence data rather than symptom labels; that is the first item on the
[roadmap](docs/blog.md#what-i-would-do-next).

---

## Architecture

```mermaid
flowchart LR
    Raw[Raw data] --> DVC[DVC remote]
    DVC --> Clean[Clean]
    Clean --> Validate[Data contract]
    Validate --> Transform[Split / encode]
    Transform --> Train[Train + Hyperopt]
    Train --> MLflow[(MLflow registry)]
    MLflow -->|@champion| Image[Docker image]
    Image --> API[FastAPI]
    API --> Store[(Prediction store)]
    Store --> Evidently[Evidently drift]
    Scheduler[Cloud Scheduler 06:00 UTC] --> Evidently
    Evidently --> Dashboard[/monitoring]
    Evidently -->|alert| Alert[Cloud Monitoring email]
    Evidently -->|repeated failure| Retrain[Guarded retrain]
    Retrain --> MLflow
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the GCP deployment topology,
the optional AWS reference stack, and design decisions.

---

## Screenshots

| Prediction (deployed demo) | Monitoring (deployed demo) |
|---|---|
| <img src="images/demo-predict.png" width="480" alt="Prediction demo"> | <img src="images/monitoring.png" width="480" alt="Monitoring dashboard"> |

| Cloud Run service | Cloud SQL |
|---|---|
| <img src="images/cloud-run.png" width="480" alt="Cloud Run service"> | <img src="images/cloudsql.png" width="480" alt="Cloud SQL backups and deletion protection"> |

| CI green | MLflow / registry |
|---|---|
| <img src="images/ci-green.png" width="480" alt="GitHub Actions green"> | <img src="images/mlflow.png" width="480" alt="MLflow experiments"> |

| Terraform: no drift | Cloud Monitoring drift alert |
|---|---|
| <img src="images/terraform-plan.png" width="480" alt="terraform plan reports no changes"> | <img src="images/drift-alert.png" width="480" alt="Cloud Monitoring drift alert notification"> |

See [docs/SCREENSHOTS.md](docs/SCREENSHOTS.md) for the full evidence index.

---

## Deployed demo (retired)

The system ran on GCP: a Cloud Run service, a Cloud SQL Postgres instance, a
Secret Manager entry for the connection string, an Artifact Registry repository,
and a daily Cloud Run Job triggered by Cloud Scheduler at 06:00 UTC. The
infrastructure was Terraform-managed with state in GCS.

It was deployed to exercise the full loop under real network conditions, then
recorded, screenshotted, and torn down with `make gcp-destroy CONFIRM=gcp-demo`
to stop billing. **Nothing is live now.**

Evidence:

- Screenshots: [docs/SCREENSHOTS.md](docs/SCREENSHOTS.md)
- Walkthrough: [demo.mp4](https://github.com/Danselem/weather_health/releases/download/v1.0.1/demo.mp4)

To reproduce it in your own project:

```bash
make gcp-bootstrap        # Cloud SQL, secret, runtime SA, registry
make gcp-harden           # backups, deletion protection, budget alert
make gcp-deploy           # build amd64 image, deploy to Cloud Run
make gcp-monitoring-deploy
make gcp-seed             # give the monitoring window labelled rows
make gcp-status
```

`/predict` and `/feedback` are rate-limited (60 req/min per instance/IP); set
`API_KEY` to require `X-API-Key` on those endpoints. See
[docs/GCP_DEPLOYMENT.md](docs/GCP_DEPLOYMENT.md) for the full procedure and
[docs/RUNBOOK.md](docs/RUNBOOK.md) for operations.

### GCP operations

```bash
make gcp-bootstrap   # recreate Cloud SQL, secret, runtime SA, registry after teardown
make gcp-harden      # SQL backups, deletion protection, budget alert
make gcp-seed               # send reference-like rows for a demo window
make gcp-monitoring-deploy  # scheduled Evidently Cloud Run Job
make gcp-monitoring-run     # execute monitoring once
make gcp-monitoring-status  # job/scheduler status
make gcp-smoke       # health, ready, version, predict, feedback, stats
make gcp-status      # Cloud Run, Cloud SQL, secret, registry
make gcp-logs        # recent Cloud Run logs
make gcp-deploy      # build linux/amd64 image + deploy
make gcp-deploy-current  # fetch champion, then deploy
make gcp-destroy CONFIRM=gcp-demo   # delete only the demo resources
make gcp-terraform-destroy          # Terraform-managed resources only
```

## Quick start

```bash
git clone https://github.com/Danselem/weather_health.git
cd weather_health

uv sync --frozen
cp .env.example .env          # add DagsHub/DVC credentials if needed
dvc pull                      # data, model, and reference artifacts
```

Run the reproducible pipeline:

```bash
make dvc                      # clean → validate → transform → train → evaluate → ablation → analysis
make test                     # 35 tests, coverage gate in CI
make quality_checks           # ruff / black / mypy
```

Serve the model:

```bash
make serve_local              # http://localhost:8080/demo
curl -X POST http://localhost:8080/predict \
  -H 'Content-Type: application/json' --data @sample_input.json
```

Start the monitoring demo:

```bash
make start-monitoring         # API :8000, Grafana :3000, Adminer :8081, Postgres :5432
make drift-demo               # generate drift + run the gate
make observe                  # compare logged predictions with the reference
```

---

## What is demonstrated

| Capability | Implementation |
|---|---|
| Configuration | Hydra env/model groups, flattened at runtime |
| Data versioning | DVC pipeline + DagsHub remote |
| Data quality | Schema/range/class/conflict checks |
| Experiment tracking | MLflow params, metrics, signatures, artifacts |
| Model registry | `@champion` alias, traceable run IDs |
| Reproducibility | Seeds, DVC lock, config, test isolation |
| Serving | FastAPI, Docker, `/health`, `/ready`, `/version`, `/predict` |
| Observability | Prediction logging, `/feedback`, `/stats`, confidence + top-k |
| Drift monitoring | Evidently tests against a pinned reference |
| Dashboards | In-app `/monitoring` page + local Grafana stack |
| Alerting | Cloud Monitoring email uptime/drift alerts; optional webhook |
| Retraining | Cloud Scheduler monitoring + guarded GitHub retrain workflow |
| CI/CD | Lint, mypy, coverage, DVC repro, quality gate, Docker smoke, Checkov, Terraform validate |
| Infrastructure | **GCP (deployed, then retired):** Cloud Run/Cloud SQL/Secret Manager; **reference:** AWS ECS Terraform |

---

## Project layout

```text
weather_health/
├── config/                  # Hydra base, env, model, cloud configs
├── data/                    # DVC-managed raw/interim/processed data
├── infra-aws/               # optional AWS reference stack (not deployed)
├── infra-gcp/               # GCP stack (retired) + GCS state
├── infra/                   # archived legacy MLflow stack
├── k8s/                     # local kind manifests
├── monitoring/              # compose stack, Grafana, runbook
├── reports/                 # DVC-managed metrics and plots
├── scripts/                 # rollback helper
├── service/                 # FastAPI app and serving Dockerfile
├── src/                     # pipeline, training, evaluation, monitoring
├── tests/                   # unit, artifact, API, and drift tests
├── dvc.yaml                 # reproducible pipeline stages
├── params.yaml              # DVC-facing paths and settings
├── prefect.yaml             # training + daily monitoring deployments
├── docs/                    # architecture, runbook, ADRs, model/data cards, blog, changelog
└── Makefile                 # developer entry points (make help)
```

---

## Local load test

Manual Locust run against a warmed local API with rate limiting disabled:

| Metric | Result |
|---|---:|
| Requests | 317 over 20s |
| Throughput | 16.1 req/s |
| Failures | 0.00% |
| p50 / p95 / p99 | 13 / 27 / 38 ms |

Run it with:

```bash
RATE_LIMIT_PER_MINUTE=0 uv run uvicorn service.app:app --port 18084
LOCUST_HOST=http://127.0.0.1:18084 make loadtest
```

The deployed service was rate-limited, so use the local server for a clean latency benchmark.

## Data and scientific findings

- 5,200 raw rows → 4,981 after duplicate removal; 45 features; 11 classes.
- Every cleaned feature combination maps to exactly one label. The dataset is
  deterministic by construction; headline metrics are not real clinical skill.
- Weather features carry little standalone signal. The model primarily learns
  symptom-to-disease patterns.
- Calibration is strong on the synthetic test set, but external/temporal
  validation is still missing.
- Slices and SHAP are descriptive, not a formal fairness certification.

Artifacts:

- `reports/evaluation_metrics.csv`
- `reports/ablation_metrics.csv`
- `reports/calibration_metrics.csv` + `reports/reliability_diagram.png`
- `reports/cv_metrics.csv`
- `reports/slice_metrics.csv`
- `reports/shap_summary.png` + `reports/shap_feature_importance.csv`

---

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:

1. Ruff + mypy on core modules
2. `dvc pull` + pytest with coverage gate
3. `dvc repro` + data contract + model quality gate
4. Docker build + container `/ready` and `/predict` smoke test
5. Terraform format/validate + Checkov high-severity scan

`.github/workflows/deploy.yml` is manual and environment-gated:

- fetches `lightgbm_best_model@champion`
- builds and pushes an ECR image tagged with the model version
- registers a new ECS task definition and updates the service
- smoke-tests `/ready` and `/predict`

`.github/workflows/retrain.yml` runs on `repository_dispatch` or manually. It
trains, evaluates, runs the quality gate, and registers a new champion, but
never deploys automatically.

Rollback:

```bash
./scripts/rollback.sh <cluster> <service> <task-family> <revision>
```

### Deployment targets

- **GCP Cloud Run (deployed, then retired):** Cloud Run + Cloud SQL Postgres,
  `linux/amd64` image, `max-instances=5`. Torn down after the evidence was
  captured; see [Deployed demo](#deployed-demo-retired).
  - Reproduce with `make gcp-bootstrap && make gcp-deploy`.
  - See [docs/GCP_DEPLOYMENT.md](docs/GCP_DEPLOYMENT.md).
- **AWS ECS (IaC):** private subnets, Secrets Manager, remote state, and
  environment-gated deploy workflow. Terraform is validated but not applied.

---

## Documentation

- [Project write-up](docs/blog.md)
- [How this is described](docs/POSITIONING.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Screenshot index](docs/SCREENSHOTS.md)
- [Runbook](docs/RUNBOOK.md)
- [GCP deployment](docs/GCP_DEPLOYMENT.md)
- [Model card](docs/MODEL_CARD.md)
- [Data card](docs/DATA_CARD.md)
- [Monitoring runbook](monitoring/README.md)
- [Architecture decisions](docs/adr/)
- [Changelog](docs/CHANGELOG.md)
- [DVC pipeline](.dvc/README.md)
- [AWS infrastructure](infra-aws/README.md)

---

## Limitations

- Synthetic, deterministic labels. The accuracy measures dataset construction,
  not predictive skill.
- No external or temporal validation.
- The ablation shows weather adds nothing; symptoms alone beat the full feature
  set, so the weather premise is untested by this dataset.
- Alert delivery is email only; retraining requires optional secrets/webhooks.
- AWS stack is validated but not applied in this repository.
- The GCP demo was torn down. If you redeploy it, run
  `make gcp-destroy CONFIRM=gcp-demo` when you are done.

## Roadmap

- **Test the weather premise properly.** Forecast public ILI incidence
  (CDC ILINet or ECDC) from weather, scored on MAE against a seasonal-naive
  baseline with a time-based split.
- Formal fairness audit and calibration under distribution shift.
- HTTPS listener + WAF for the ALB.
- Cost/performance benchmark for Cloud Run autoscaling.

---

## License

MIT — see [LICENSE](LICENSE).
