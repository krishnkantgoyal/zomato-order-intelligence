# Decision records


## DR-1: prep_time_min excluded, rider_load kept
- **Context:** the ETA is shown when the order is placed. prep_time_min is the actual kitchen time; rider_load is the rider's current queue.
- **Decision:** exclude prep_time_min (unknown at that moment; avg_prep_min from restaurants.csv is used instead); keep rider_load.
- **Consequence:** a slightly higher RMSE than with the leaky column, but the offline numbers are honest and the API asks only for what is known at order time.

## DR-2: Model selection by cross-validation, test used once
- **Context:** many candidate models and settings.
- **Decision:** choose by mean 5-fold CV metric on the training set (ETA: RMSE; cancel: PR-AUC); the test set appears once (FINAL row).
- **Consequence:** Lasso (ETA) and default logistic regression (cancel, a near-tie with XGBoost) were chosen; both are small, fast and explainable.

## DR-3: Cancellation threshold chosen by business cost
- **Context:** a missed cancellation costs INR 120, a confirmation call INR 15.
- **Decision:** sweep 0.05–0.95 on training out-of-fold probabilities and take the cheapest threshold (0.10).
- **Consequence:** test cost falls from 7,262 to 5,537 INR per 1,000 orders, at the price of many false alarms (precision 0.21).

## DR-4: Level-2 injection check uses the heuristic, not Qwen 0.5B
- **Context:** the 0.5B model answered the same word for every test prompt.
- **Decision:** use the brief's stub heuristic (intent pattern); keep the model path behind LEVEL2_MODE=llm.
- **Consequence:** level 2 recall 0.8 with no false positives on the test prompts; it can still be fooled by new phrasings.

## Risk register

| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Input drift (longer distances, more heavy rain) | medium | ETA under-estimates | weekly PSI check; retrain rule |
| Unfair flag rates across cities | medium | some cities get more calls | monitor selection ratio; per-city thresholds review |
| Prompt injection via /support/ask | medium | policy leaks / wrong promises | two-level input guard, output guard, refusal threshold |
| Wrong policy answer from the small LLM | high | customer misinformed | grounded prompt, judge evaluation, human escalation |
| Personal data in logs | low | privacy breach | logs store no request bodies or identifiers |
