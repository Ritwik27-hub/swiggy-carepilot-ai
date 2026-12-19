# Swiggy CarePilot AI

## Overview

This local Python project implements the exam brief's Swiggy Care Copilot. It predicts refund requests, routes care tickets, retrieves handbook passages and answers care questions through a tool-using agent. All orders, tickets and policies are synthetic. The project has no paid services or external LLM calls.

## Setup

Use Python 3.10. From the repository root on Windows PowerShell, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first use of MiniLM downloads the public `all-MiniLM-L6-v2` model into `.cache/huggingface`. Later runs use the local cache. The project runs on CPU. On systems that select a GPU build of PyTorch, install its matching CPU build before installing the pinned requirements.

## How to reproduce

Run these commands from the repository root in the order shown. They regenerate the synthetic data, derived tables, models and reports. Training the neural network and tuning the models can take several minutes.

```text
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.eda
python -m src.segments
python -m src.train
python -m src.tune
python -m src.diagnostics
python -m src.interpret
python -c "from src.text import train_tfidf; train_tfidf()"
python -m src.ticket_nn
python -m src.compare_text
python -m src.rag_eval
python -m src.agent_eval
python -m src.api_checks
```

To serve the API locally, run `python -m uvicorn app:app --host 127.0.0.1 --port 8765`. The API exposes GET `/health` and POST `/predict-risk`, `/triage` and `/ask`. The request examples and actual responses are in `docs/api_log.md`. Stop the server with Ctrl+C.

## Repository layout

`src/` contains reusable code and evaluation scripts. `data/raw/` contains untouched generator outputs and `data/processed/` contains derived tables and the policy index. `models/` contains saved models and the registry. `prompts/` contains the system prompt. `docs/` contains the measured reports. `app.py` serves the local API.

## Versions used

The project was run with Python 3.10.9, NumPy 1.26.4, pandas 2.3.0, scikit-learn 1.5.2, XGBoost 2.1.4, PyTorch 2.5.1 and sentence-transformers 3.4.1. All installed package versions are pinned in `requirements.txt`.

## Results summary

| Measure | Result |
| --- | --- |
| Champion refund model | XGBoost, training CV ROC AUC 0.7757 |
| Champion test ROC AUC / F1 at 0.5 | 0.7965 / 0.3168 |
| Chosen threshold / test cost | 0.20 / 6,270 INR |
| Ticket classifier macro-F1 | TF-IDF 0.9500, MiniLM MLP 0.9779 |
| Section retrieval hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) |
| Agent scenarios | 8/8 passed |

See `docs/modelling_report.md`, `docs/text_report.md`, `docs/rag_report.md` and `docs/agent_report.md` for the full results. The threshold and retrieval cutoff were selected using the specified evaluation examples, which limits independent validation.

## Model card

The refund model is intended to prioritize human review of synthetic food-delivery orders. It uses order, delivery, customer and segment features. The data is generated and does not establish performance on real customers. Delivery timing is only available after the relevant events occur, which limits early use.

The test set contains 634 Metro orders with 67 refunds and 166 Tier-2 orders with 18 refunds. At the selected threshold, recall is 0.4478 and 0.5556 respectively, and precision is 0.4478 and 0.3226. The small Tier-2 sample makes these estimates uncertain. The absolute risky-share, recall and precision gaps are 0.0811, 0.1078 and 0.1252. Review these differences with larger, representative data before use.

The regularization, forest importance and permutation checks in `docs/modelling_report.md` provide supporting interpretation. High-risk flags require human review under policy P12. The score must not automatically reject a refund. Policy answers can retrieve the wrong section, as shown in `docs/rag_report.md`.

## Monitoring and retraining

For a future monitored deployment, review these signals weekly once outcomes are available.

| Signal | Trigger for review and retraining assessment |
| --- | --- |
| Refund rate | Absolute change of 3 percentage points from the training rate for two weeks |
| Delivery delay distribution | Median delay changes by 10 minutes for two weeks |
| Ticket category mix | Any category share changes by 10 percentage points for two weeks |
| City-tier recall gap | Absolute gap above 0.15 for two weeks with at least 30 positives per group |

Investigate data quality and policy changes first. Retrain on an approved, versioned dataset when drift persists, then validate on a fresh holdout and review fairness before promoting a model. These are proposed triggers for this synthetic project.

## Versioning

Git contains source, configuration, reports and the small required data and model artifacts. For larger datasets and frequent model versions, use a data and model version control system such as DVC for artifact storage and version references. Code alone cannot reproduce a trained model if the data, split, dependencies or random seed differ. The registry in `models/model_registry.md` records the training data and metrics for each saved version.

## Responsible AI checklist

| Item | Status | Evidence or reason |
| --- | --- | --- |
| Data representativeness | Not met | Synthetic data has not been validated against real orders. |
| Missing data and outliers | Met | `docs/data_audit.md` documents imputation and retained flags. |
| Bias evaluated on all groups | Not met | `docs/modelling_report.md` evaluates city tiers only. |
| Stability under cross-validation | Met | `docs/modelling_report.md` records five-fold scores and variation. |
| Explainability | Met | `docs/modelling_report.md` includes coefficients and feature importance. |
| Privacy | Met | `docs/data_audit.md` and the generator describe synthetic data without real customer records. |
| Human oversight | Met | This model card requires review of high-risk decisions under P12. |
| Continuous monitoring | Not met | Triggers are documented above. No live monitoring service is implemented. |
