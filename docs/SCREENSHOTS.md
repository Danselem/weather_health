# Screenshot and Evidence Index

## Walkthrough

| Asset | Evidence |
|---|---|
| [`demo.mp4`](https://cdn.jsdelivr.net/gh/Danselem/weather_health@main/docs/assets/demo.mp4) | Full 6-minute walkthrough (streams in the browser) |
| [`demo-preview.gif`](../images/demo-preview.gif) | 16-second preview of the prediction flow |

## Deployed product (retired)

| Image | Evidence |
|---|---|
| [`demo-predict.png`](../images/demo-predict.png) | `/demo` prediction with confidence and top-k |
| [`demo-feedback.png`](../images/demo-feedback.png) | Feedback capture with the request ID |
| [`monitoring.png`](../images/monitoring.png) | `/monitoring`: status, window, rows, coverage |
| [`monitoring-json.png`](../images/monitoring-json.png) | `/monitoring.json` machine-readable summary |
| [`swagger.png`](../images/swagger.png) | Swagger with the prefilled prediction example |
| [`swagger2.png`](../images/swagger2.png) | Alternate Swagger view |

## Analysis figures

These are tracked snapshots copied from the DVC report outputs by
`make docs-figures`:

| Image | Metric |
|---|---|
| [`ablation-metrics.png`](../images/reports/ablation-metrics.png) | Weather vs symptoms vs full feature set |
| [`reliability-diagram.png`](../images/reports/reliability-diagram.png) | Calibration |
| [`slice-metrics.png`](../images/reports/slice-metrics.png) | Age/gender slices |
| [`shap-summary.png`](../images/reports/shap-summary.png) | SHAP attribution |
| [`confusion-matrix.png`](../images/reports/confusion-matrix.png) | Held-out confusion matrix |

## Operations

| Image | Evidence |
|---|---|
| [`cloud-run.png`](../images/cloud-run.png) | Cloud Run service and revision |
| [`cloudsql.png`](../images/cloudsql.png) | Cloud SQL backups and deletion protection |
| [`monitoring-job.png`](../images/monitoring-job.png) | Cloud Run Job execution history |
| [`scheduler.png`](../images/scheduler.png) | Daily 06:00 UTC scheduler |
| [`terraform-plan.png`](../images/terraform-plan.png) | `terraform plan`: no changes against the deployed stack |
| [`drift-alert.png`](../images/drift-alert.png) | Cloud Monitoring drift alert notification |
| [`ci-green.png`](../images/ci-green.png) | GitHub Actions all green |
| [`mlflow.png`](../images/mlflow.png) | MLflow experiments / registry |
| [`dagshubexp.png`](../images/dagshubexp.png) | DagsHub experiment view |

## Local-only monitoring

The local compose stack still uses Grafana and Adminer. Those screenshots are
kept for the local monitoring runbook but are not part of the deployed GCP story:

- `images/grafana.png`
- `images/adminer.png`
- `images/prefect.png`

## Notes

- The demo ran on GCP Cloud Run + Cloud SQL and has since been torn down.
- AWS ECS Terraform is an optional reference stack and is not deployed.
- Do not commit screenshots containing secrets, tokens, database URLs, billing
  details, or personal email addresses.
