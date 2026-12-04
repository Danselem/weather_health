# Positioning

How to describe this project as a platform demonstration rather than an accuracy
result. The repo is the evidence; this page is the wording.

## Why the framing matters

The dataset is deterministic by construction: every cleaned feature combination
maps to exactly one label. So 0.9789 accuracy measures dataset construction, and
the ablation shows it plainly — weather-only 0.3761, symptoms-only 0.9870, full
0.9799. A reviewer who reads the headline number first will discount everything
below it.

Lead with what is genuinely hard to find: a deployment that cannot promote
itself, a drift gate that separates drift from thin data, and a retrain loop that
stops for a human.

## One-liner

> MLOps engineer: reproducible pipelines, drift gating, and retraining loops that
> stay under human control.

## CV entry

> **Weather-Health MLOps** · Python, DVC, MLflow, Evidently, FastAPI, Docker,
> Terraform, GCP
>
> - Built an end-to-end ML platform where CI re-runs `dvc repro` and enforces a
>   model quality gate before any artifact is registered; data, model, and
>   drift-reference sets are content-addressed and versioned.
> - Implemented a promotion contract: deployment can only read the MLflow
>   `@champion` alias, and no training path can move that alias on its own.
> - Designed a drift gate with a low-sample guard — windows under 300 rows return
>   `insufficient_data` instead of alerting — plus a dataset-level drift-share
>   threshold, eliminating false alarms from thin samples.
> - Made retraining human-gated: sustained drift opens a PR that trains,
>   evaluates, and passes the quality gate, then stops for review.
> - Deployed on GCP (Cloud Run, Cloud SQL, Secret Manager, Cloud Scheduler) with
>   Terraform-managed infrastructure, a daily monitoring job, and budget/uptime
>   alerts; captured evidence and tore the stack down.

## LinkedIn

> **Weather-Health MLOps — a platform project**
>
> I built the loop around the model rather than the model itself: versioned data
> and artifacts with DVC, experiment tracking and a champion alias in MLflow,
> containerized serving, prediction logging, Evidently drift detection, and a
> retrain path that cannot ship without a human.
>
> The parts I find most interesting are the failure modes. A drift gate is
> useless if it fires on a quiet week, so it reports `insufficient_data` below
> 300 rows and judges real drift on dataset drift share rather than any single
> noisy column. A retrain loop is dangerous if it can deploy itself, so it stops
> at a reviewed PR. The deployment ran on GCP with Terraform-owned
> infrastructure and a daily Cloud Run monitoring job, and I tore it down after
> capturing the evidence.
>
> The dataset is deliberately synthetic: deterministic labels make it a poor
> test of modelling skill but an excellent test of the platform, because drift
> can be injected on demand.
>
> Walkthrough and screenshots:
> https://github.com/Danselem/weather_health

## Language to avoid

| Do not say | Say instead |
|---|---|
| "97.9% accuracy" | "drift gating with a low-sample guard" |
| "trained a disease prediction model" | "built the training, promotion, and monitoring loop" |
| "deployed to GCP" on its own | "Terraform-owned GCP deployment with budget and uptime alerts" |

The accuracy number belongs in the technical write-up, next to the ablation and
its caveat. It does not belong in a CV or profile summary, where it is read
without context and cannot be defended.

## Where the evidence lives

- [README](../README.md) — loop, ablation, screenshots
- [Model card](MODEL_CARD.md) — metrics and what they do not show
- [Blog](blog.md) — the rebuild story and the failure modes
- [Screenshot index](SCREENSHOTS.md) — deployed evidence
- [Walkthrough](https://cdn.jsdelivr.net/gh/Danselem/weather_health@main/docs/assets/demo.mp4)
- [Architecture](ARCHITECTURE.md) — GCP topology (retired) and AWS reference
