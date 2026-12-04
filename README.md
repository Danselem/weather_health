# Weather-Health MLOps

[![CI](https://github.com/Danselem/weather_health/actions/workflows/ci.yml/badge.svg)](https://github.com/Danselem/weather_health/actions/workflows/ci.yml)
[![Deployment](https://img.shields.io/badge/Cloud%20Run-deployed%20%26%20retired-9AA0A6)](#deployed-demo-retired)
[![DagsHub](https://img.shields.io/badge/DagsHub-experiments-1B1F23)](https://dagshub.com/Danselem/weather_health/experiments)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end MLOps platform, demonstrated on a deliberately easy model: data
versioning, a reproducible training pipeline, a champion promotion contract,
containerized serving, prediction logging, a drift gate with a low-sample guard,
and a retrain loop that cannot ship without a human.

The task is 11-class weather/symptom disease classification. The model is a
**stand-in** — the dataset is synthetic and symptom-driven, so its accuracy
measures dataset construction, not modelling skill. The loop around the model is
the artifact.

> **Why synthetic data?** Because it makes drift injectable. A deterministic
> label function lets the demo produce a controlled distribution shift on demand,
> which is exactly what a drift gate needs in order to be shown failing and then
> recovering. Real data does not give you that control. The cost is that no
> accuracy number here is evidence of predictive skill.

**Deployment:** Cloud Run + Cloud SQL, deployed and later retired — [see the record](#deployed-demo-retired)
**Walkthrough:** [watch the 6-minute demo](https://cdn.jsdelivr.net/gh/Danselem/weather_health@main/docs/assets/demo.mp4)

**Contents:** [Loop](#the-loop) · [Architecture](#architecture) · [Model](#the-model-is-a-stand-in) · [Screenshots](#screenshots) · [Quick start](#quick-start) · [Tracking](#experiment-tracking) · [Evidence](#deployed-demo-retired) · [Docs](#documentation)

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
2. **The drift gate distinguishes drift from thin data.** A window under 300 rows
   returns `insufficient_data` and alerts nobody. A real shift is judged on
   dataset drift share, not on any single noisy column.
3. **Retraining cannot ship without a human.** Repeated drift opens a retrain PR
   that trains, evaluates, and passes the quality gate — then stops. A person
   merges and deploys.

---

## Architecture

```mermaid
flowchart LR
    Raw["Raw data"] --> DVC["DVC remote"]
    DVC --> Clean["Clean"]
    Clean --> Validate["Data contract"]
    Validate --> Transform["Split / encode"]
    Transform --> Train["Train + Hyperopt"]
    Train --> Registry[("MLflow registry")]
    Registry -->|"@champion"| Image["Docker image"]
    Image --> API["FastAPI"]
    API --> Store[("Prediction store")]
    Store --> Drift["Evidently drift"]
    Scheduler["Cloud Scheduler<br/>06:00 UTC"] --> Drift
    Drift --> Dashboard["/monitoring"]
    Drift -->|"alert"| Alert["Cloud Monitoring email"]
    Drift -->|"repeated failure"| Retrain["Guarded retrain"]
    Retrain --> Registry
```

See [Architecture](docs/ARCHITECTURE.md) for the GCP deployment topology, the
optional AWS reference stack, and the design decisions behind them.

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

Weather contributes nothing, and symptoms alone beat the full feature set — so the
model learns symptom lookup, not weather-driven disease.

For completeness: held-out test accuracy 0.9789, macro F1 0.9793, 5-fold CV
0.9794 ± 0.0035. Those numbers are reported, not claimed.

What survives the ablation is methodology: a test set scored exactly once,
cross-validated confidence intervals, calibration, and slice reporting. Details
are in the [model card](docs/MODEL_CARD.md) and [data card](docs/DATA_CARD.md).
A real weather→disease claim needs incidence data rather than symptom labels;
that is the first item on the [roadmap](#roadmap).

Artifacts: `reports/evaluation_metrics.csv`, `reports/ablation_metrics.csv`,
`reports/calibration_metrics.csv`, `reports/cv_metrics.csv`,
`reports/slice_metrics.csv`, `reports/shap_feature_importance.csv`.

---

## Screenshots

| Prediction | Monitoring |
|---|---|
| <img src="images/demo-predict.png" width="480" alt="Prediction demo"> | <img src="images/monitoring.png" width="480" alt="Monitoring dashboard"> |

| CI green | Terraform: no drift |
|---|---|
| <img src="images/ci-green.png" width="480" alt="GitHub Actions green"> | <img src="images/terraform-plan.png" width="480" alt="terraform plan reports no changes"> |

| Cloud Monitoring drift alert | Cloud Run service |
|---|---|
| <img src="images/drift-alert.png" width="480" alt="Cloud Monitoring drift alert notification"> | <img src="images/cloud-run.png" width="480" alt="Cloud Run service"> |

Full evidence set, including Cloud SQL and Swagger: [screenshot index](docs/SCREENSHOTS.md).

---

## Quick start

```bash
git clone https://github.com/Danselem/weather_health.git
cd weather_health

uv sync --frozen
cp .env.example .env      # DagsHub/DVC credentials if you need them
dvc pull                  # data, model, and reference artifacts
```

Run the pipeline and tests:

```bash
make dvc                  # clean → validate → transform → train → evaluate → ablation → analysis
make test
make quality_checks       # isort, black, ruff, mypy
```

Serve it, or run the local monitoring stack:

```bash
make serve_local          # http://localhost:8080/demo
make start-monitoring     # API :8000, Grafana :3000, Adminer :8081, Postgres :5432
make drift-demo           # generate drift and run the gate
make observe              # compare logged predictions with the reference
```

---

## Experiment tracking

Experiments and the champion alias live in MLflow, backed by DagsHub.

| Surface | Link |
|---|---|
| Experiments | https://dagshub.com/Danselem/weather_health/experiments |
| MLflow UI | https://dagshub.com/Danselem/weather_health.mlflow/ |

The registry holds `lightgbm_best_model`, promoted by moving the `@champion`
alias. A deployment resolves that alias, never a run ID, so the promoted artifact
and the served artifact cannot drift apart.

---

## Deployed demo (retired)

The system ran on GCP: a Cloud Run service, a Cloud SQL Postgres instance, a
Secret Manager entry for the connection string, an Artifact Registry repository,
and a daily Cloud Run Job triggered by Cloud Scheduler at 06:00 UTC. The
infrastructure was Terraform-managed with state in GCS.

It was deployed to exercise the full loop under real network conditions, then
recorded, screenshotted, and torn down with `make gcp-destroy CONFIRM=gcp-demo`
to stop billing. **Nothing is live now.**

<video src="https://cdn.jsdelivr.net/gh/Danselem/weather_health@main/docs/assets/demo.mp4" controls preload="metadata" width="720"></video>

*If the player does not load, [open the walkthrough](https://cdn.jsdelivr.net/gh/Danselem/weather_health@main/docs/assets/demo.mp4) — it streams instead
of downloading.*

Evidence: [screenshots](docs/SCREENSHOTS.md) · walkthrough below

Recreate it in your own project:

```bash
make gcp-bootstrap           # Cloud SQL, secret, runtime SA, registry
make gcp-harden              # backups, deletion protection, budget alert
make gcp-deploy              # build amd64 image, deploy to Cloud Run
make gcp-monitoring-deploy   # scheduled Evidently Cloud Run Job
make gcp-seed                # give the monitoring window labelled rows
```

| Command | Purpose |
|---|---|
| `make gcp-status` | Cloud Run, Cloud SQL, secret, registry |
| `make gcp-smoke` | health, ready, version, predict, feedback, stats |
| `make gcp-monitoring-run` | execute the drift job once |
| `make gcp-monitoring-status` | job and scheduler state |
| `make gcp-logs` | recent Cloud Run logs |
| `make gcp-deploy-current` | fetch the champion, then deploy |
| `make gcp-destroy CONFIRM=gcp-demo` | delete only the demo resources |

`/predict` and `/feedback` are rate-limited (60 req/min per instance/IP); set
`API_KEY` to require `X-API-Key` on those endpoints. Procedure:
[GCP deployment](docs/GCP_DEPLOYMENT.md). Operations: [runbook](docs/RUNBOOK.md).

---

## What is demonstrated

| Capability | Implementation |
|---|---|
| Configuration | Hydra env/model groups, flattened at runtime |
| Data versioning | DVC pipeline + DagsHub remote |
| Data quality | Schema, range, class, and conflict checks |
| Experiment tracking | MLflow params, metrics, signatures, artifacts |
| Model registry | `@champion` alias, traceable run IDs |
| Reproducibility | Seeds, DVC lock, pinned config, test isolation |
| Serving | FastAPI, Docker, `/health`, `/ready`, `/version`, `/predict` |
| Observability | Prediction logging, `/feedback`, `/stats`, confidence + top-k |
| Drift monitoring | Evidently tests against a pinned reference |
| Dashboards | In-app `/monitoring` page + local Grafana stack |
| Alerting | Cloud Monitoring email uptime/drift alerts; optional webhook |
| Retraining | Cloud Scheduler monitoring + guarded GitHub retrain workflow |
| CI/CD | Lint, mypy, coverage, DVC repro, quality gate, container smoke, Checkov, Terraform validate |
| Infrastructure | **GCP (deployed, then retired):** Cloud Run, Cloud SQL, Secret Manager; **reference:** AWS ECS Terraform |

---

## Local load test

Manual Locust run against a warmed local API with rate limiting disabled:

| Requests | Throughput | Failures | p50 / p95 / p99 |
|---:|---:|---:|---:|
| 317 over 20s | 16.1 req/s | 0.00% | 13 / 27 / 38 ms |

```bash
RATE_LIMIT_PER_MINUTE=0 uv run uvicorn service.app:app --port 18084
LOCUST_HOST=http://127.0.0.1:18084 make loadtest
```

The deployed service was rate-limited, so a local server is the honest latency
benchmark target.

---

## CI/CD

`ci.yml` runs on every push and pull request:

1. Ruff + mypy on core modules, plus a Markdown link check.
2. `dvc pull` + pytest with a coverage gate.
3. `dvc repro` + data contract + model quality gate.
4. Docker build + container `/ready` and `/predict` smoke test.
5. Terraform format/validate + Checkov high-severity scan.

`retrain.yml` runs on `repository_dispatch` or manually: it trains, evaluates,
runs the quality gate, and registers a new champion — but never deploys.
`deploy.yml` is manual and environment-gated, and targets the AWS reference
stack. See [architecture](docs/ARCHITECTURE.md) for deployment targets.

---

## Project layout

```text
weather_health/
├── config/        # Hydra base, env, model, cloud configs
├── data/          # DVC-managed raw/interim/processed data
├── docs/          # architecture, runbook, ADRs, model/data cards, blog
├── infra-aws/     # optional AWS reference stack (not deployed)
├── infra-gcp/     # GCP stack (retired) + GCS state
├── monitoring/    # compose stack, Grafana, runbook
├── reports/       # DVC-managed metrics and plots
├── scripts/       # deploy, teardown, rollback, docs checks
├── service/       # FastAPI app and serving Dockerfile
├── src/           # pipeline, training, evaluation, monitoring
├── tests/         # unit, artifact, API, and drift tests
├── dvc.yaml       # reproducible pipeline stages
├── params.yaml    # DVC-facing paths and settings
└── Makefile       # developer entry points (make help)
```

---

## Documentation

**Start here**

- [Project write-up](docs/blog.md)
- [How this project is described](docs/POSITIONING.md)
- [Screenshot index](docs/SCREENSHOTS.md)

**Reference**

- [Architecture](docs/ARCHITECTURE.md)
- [Model card](docs/MODEL_CARD.md)
- [Data card](docs/DATA_CARD.md)
- [Architecture decisions](docs/adr/)

**Operations**

- [Runbook](docs/RUNBOOK.md)
- [GCP deployment](docs/GCP_DEPLOYMENT.md)
- [Monitoring runbook](monitoring/README.md)
- [AWS reference infrastructure](infra-aws/README.md)

**Project**

- [Changelog](docs/CHANGELOG.md)
- [DVC pipeline](.dvc/README.md)
- [License](LICENSE)

---

## Limitations

- Synthetic, deterministic labels. The accuracy measures dataset construction,
  not predictive skill.
- No external or temporal validation.
- The ablation shows weather adds nothing; symptoms alone beat the full feature
  set, so the weather premise is untested by this dataset.
- Alert delivery is email only; retraining requires optional secrets/webhooks.
- The AWS stack is validated but not applied in this repository.
- The GCP demo was torn down. If you redeploy it, run
  `make gcp-destroy CONFIRM=gcp-demo` when you are done.

## Roadmap

- **Test the weather premise properly.** Forecast public ILI incidence (CDC
  ILINet or ECDC) from weather, scored on MAE against a seasonal-naive baseline
  with a time-based split.
- Formal fairness audit and calibration under distribution shift.
- HTTPS listener + WAF for the ALB.
- Cost/performance benchmark for Cloud Run autoscaling.

---

## License

MIT — see [LICENSE](LICENSE).
