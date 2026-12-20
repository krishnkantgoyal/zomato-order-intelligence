# Zomato Order Intelligence

A 20-day capstone sprint (1–20 December 2026) that builds one reproducible system on synthetic food-delivery data: a cleaned and audited order dataset (Part A), a delivery-time model, a cancellation-risk classifier and a neural challenger (Part B), customer segments, anomaly detection and a restaurant recommender (Part C), a support assistant with retrieval and guardrails (Part D), and a served, monitored, fairness-checked API (Part E). All data is synthetic, created by `data/generate_data.py`.

## Layout

| path | contents |
|---|---|
| data/ | generator, its 8 output files, train/test splits (Part A), oos_questions.json (Part D) |
| src/ | cleaning.py (Part A), features.py (shared features + pipelines), customer_intel.py (Part C), report_utils.py |
| scripts/ | one runnable script per Part / stage (listed below) |
| reports/ | one Markdown report per Part / stage |
| experiments/ | experiment_log.csv (ETA runs) |
| models/ | eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt |
| prompts/ | triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt |
| app/ | main.py (FastAPI), llm.py, triage.py, retrieval.py, assistant.py, judge.py |
| guardrails/ | input_guard.py, output_guard.py |
| mlops/ | pipeline_gates.py, monitoring.py, drift.py |
| tests/ | api_checks.py |
| docs/ | verification_log.md, model cards, decisions.md |

`logs/` (prediction log) and `chroma_store/` (vector index) are created when the code runs and are gitignored.

## Setup

Python 3.12 (stack: NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, PyTorch 2.15.0 CPU; exact pins in requirements.txt).

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce everything (from the repository root, in this order)

| command | one-line result |
|---|---|
| `python data/generate_data.py` | orders.csv rows: 12400, unique order_id 12000, duplicates 400 |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | All cleaning assertions passed. Cleaned row count: 11960 |
| `PYTHONPATH=. python scripts/partB_eta.py` | FINAL test RMSE 5.5724 (baseline 14.7496, 62.2% lower) |
| `PYTHONPATH=. python scripts/partB_cancel.py` | best CV PR-AUC 0.2615 (LogReg default); cost-optimal threshold 0.10 |
| `PYTHONPATH=. python scripts/partB_neural.py` | parameters 4289 = 4289; early stop at epoch 25; test PR-AUC 0.2819 |
| `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | K = 3; RMSE global 1.1751 vs item-based 1.0055 |
| `PYTHONPATH=. python scripts/partD_build_index.py` | Collection 'help_center' count: 18 |
| `PYTHONPATH=. python scripts/partD_triage.py` | zero-shot accuracy 0.67, few-shot 0.98 |
| `PYTHONPATH=. python scripts/partD_retrieval.py` | best: rerank, Hit@3 0.875, MRR 0.8631 |
| `PYTHONPATH=. python scripts/partD_rag_guardrails.py` | chosen threshold 0.30 (combined rate 0.9583) |
| `PYTHONPATH=. python scripts/partD_evaluation.py` | judge mean accuracy 4.0000 |
| `PYTHONPATH=. python tests/api_checks.py` | All API checks passed. |
| `PYTHONPATH=. python mlops/pipeline_gates.py` | ALL GATES PASSED |
| `PYTHONPATH=. python scripts/partE_monitoring.py` | P50 / P95 / P99 latency over 200 requests |
| `PYTHONPATH=. python scripts/partE_drift.py` | shifted test: distance_km PSI 4.89 (significant drift) |
| `PYTHONPATH=. python scripts/partE_responsible_ai.py` | selection ratio 0.65 (flagged); 3 oversight bands |

Part B scripts must run in the order shown (Stage 3 loads the Stage 2 pipeline). Part D scripts need the index from `partD_build_index.py`.

## Free-path choices

- Language model: **Qwen/Qwen2.5-0.5B-Instruct**, local on CPU through transformers, greedy decoding. It is used for triage, answers and the judge. It could not act as the level-2 injection classifier, so level 2 uses the brief's deterministic stub heuristic (see reports/partD_support_assistant.md). `LLM_MODE=stub` switches the whole assistant to the stub.
- Embeddings: **sentence-transformers/all-MiniLM-L6-v2** (384-d). Cross-encoder: **cross-encoder/ms-marco-MiniLM-L-6-v2**. Vector store: ChromaDB, in-process, persisted in chroma_store/.
- Models download once from the Hugging Face hub on first use.
- Docker: built and run with the committed Dockerfile (CPU PyTorch); evidence in docs/verification_log.md.

## Running the API

```
PYTHONPATH=. python scripts/partD_build_index.py      # once, for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health                     # {"status":"ok"}
```

Interactive docs: http://127.0.0.1:8000/docs. With Docker: `docker build -t order-intelligence .` then `docker run -p 8000:8000 order-intelligence`.

## Data dictionary

| File | Columns and meaning |
|---|---|
| orders.csv (raw, deliberately dirty) | order_id identifier; customer_id joins to customers.csv; restaurant_id joins to restaurants.csv; order_ts order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM); city with inconsistent case, stray spaces and the spelling "Bangalore"; items number of items; order_value_inr basket value in Indian Rupees, some rows stored as text such as INR 1,240; distance_km restaurant-to-customer distance; prep_time_min kitchen preparation time; rider_load orders already assigned to the rider; weather (clear, rain, heavy_rain, or the text NA); payment_mode; promo_used (0/1); delivery_time_min target of Part B, Stage 1 (ETA); cancelled (0/1) target of Part B, Stage 2 (cancellation risk); refund_issued (0/1) recorded after the order outcome. |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3). |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments; used in Part C). |
| interactions.csv | user_id, restaurant_id, rating (1 to 5). A separate rating panel: user_id is not the customer_id of customers.csv. |
| tickets.csv | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account). |
| help_center.json, golden_set.json | 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each. |
| anomaly_truth.csv | order_id of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C. |
