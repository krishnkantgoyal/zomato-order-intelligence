# Part B Stage 3 — Neural-network challenger (PyTorch)

All numbers are printed by `PYTHONPATH=. python scripts/partB_neural.py` (run after partB_cancel.py).
Same training and test files and the same fitted preprocessing as the saved Stage 2 pipeline (dense arrays).


## 1. Architecture

`CancelMLP`: input (30 features) → Linear(64) → BatchNorm1d(64) → ReLU → Linear(32) → BatchNorm1d(32) → ReLU → Linear(1) (logit; no batch norm or ReLU on the output). All linear layers use He (Kaiming normal) initialisation, biases start at 0.

| count | value |
|---|---|
| by formula: (30·64+64) + (64·32+32) + (32·1+1) + 2·64 + 2·32 | 4289 |
| by sum(p.numel() for p in model.parameters()) | 4289 |

The two counts are asserted equal. (2·64 and 2·32 are the batch-norm scale and shift parameters.)

## 2. Training setup

- Loss: `BCEWithLogitsLoss(pos_weight = negatives / positives = 14.2774)` (weighted binary cross-entropy on logits).
- Optimiser: Adam, initial learning rate 0.001. Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3).
- Validation: 20% of the training set, stratified, seed 42 (fit rows 7654, validation rows 1914).
- DataLoader: batch 256, shuffle on for training. Each batch: zero_grad → forward → loss → backward → step. Evaluation runs inside `torch.no_grad()`.
- Early stopping on validation PR-AUC, patience 8, at most 60 epochs.

## 3. Epoch table

| epoch | train_loss | val_pr_auc | lr |
|---|---|---|---|
| 1 | 1.31686 | 0.14924 | 0.00100 |
| 2 | 1.18508 | 0.21822 | 0.00100 |
| 3 | 1.12055 | 0.24484 | 0.00100 |
| 4 | 1.08457 | 0.26191 | 0.00100 |
| 5 | 1.05329 | 0.27462 | 0.00100 |
| 6 | 1.02505 | 0.28793 | 0.00100 |
| 7 | 1.00673 | 0.29281 | 0.00100 |
| 8 | 0.98447 | 0.29394 | 0.00100 |
| 9 | 0.97199 | 0.29344 | 0.00100 |
| 10 | 0.95829 | 0.29278 | 0.00100 |
| 11 | 0.94790 | 0.29349 | 0.00100 |
| 12 | 0.93432 | 0.29516 | 0.00100 |
| 13 | 0.91648 | 0.29528 | 0.00100 |
| 14 | 0.90452 | 0.29222 | 0.00100 |
| 15 | 0.89256 | 0.29085 | 0.00100 |
| 16 | 0.88568 | 0.28855 | 0.00100 |
| 17 | 0.86453 | 0.29575 | 0.00100 |
| 18 | 0.85034 | 0.28425 | 0.00100 |
| 19 | 0.84385 | 0.29488 | 0.00100 |
| 20 | 0.82383 | 0.29173 | 0.00100 |
| 21 | 0.81428 | 0.28431 | 0.00100 |
| 22 | 0.80044 | 0.28543 | 0.00050 |
| 23 | 0.79120 | 0.28572 | 0.00050 |
| 24 | 0.77612 | 0.28557 | 0.00050 |
| 25 | 0.77984 | 0.27465 | 0.00050 |

Early stopping at epoch 25: no improvement for 8 epochs. Best epoch 17, best validation PR-AUC 0.2958. The learning rate halves from 0.001 to 0.0005 at epoch 22, after the validation PR-AUC stopped improving.

Checkpoint reload: max |logit difference| on validation = 0.00e+00 (asserted < 1e-6). Best weights: models/cancel_mlp.pt.

**Epoch table:** 
1. Val PR-AUC climbs fast to about 0.29 by epoch 7, then stays flat. The best is at epoch 17 (0.2958).
2. After 4 epochs with no improvement, the scheduler halved the learning rate at epoch 22 (0.001 → 0.0005). However, it didn't help. Early stopping triggered at 25.
3. Train loss keeps falling (1.32 → 0.78) while val PR-AUC is flat or dropping, which means it's starting to overfit.

## 4. Test-set comparison (thresholds chosen by cost, never on test)

| model | threshold | threshold_from | pr_auc | recall | precision | cost_per_1000 |
|---|---|---|---|---|---|---|
| Stage 2 logistic regression | 0.1000 | train OOF cost | 0.3303 | 0.5669 | 0.2079 | 5537.2074 |
| MLP 64-32 | 0.6100 | validation cost | 0.2819 | 0.5796 | 0.2156 | 5386.7057 |

The logistic regression threshold comes from the Stage 2 cost sweep on training out-of-fold probabilities; the MLP threshold from the same cost sweep on its validation predictions (its probabilities are shifted up by the positive-class weight, hence the higher cut-off).

## 5. Recommendation (at most 150 words)

**Recommendation:**
1. Accuracy: Logistic regression ranks better in accuracy (PR-AUC 0.330 vs 0.282). The MLP has slightly higher recall (0.580 vs 0.567) and precision (0.216 vs 0.208) at its threshold.
2. Cost: the MLP is cheaper, ₹5,387 vs ₹5,537 per 1,000 orders, which is only about ₹150 less.
3. Interpretability: Logistic regression has coefficients and SHAP, so ops can see why an order was flagged. The MLP is a black box.
Final Recommendation: Logistic regression. It's better at ranking and explainable, and the cost gap is small. The MLP can be kept as a challenger.
