"""Part B Stage 3: PyTorch neural-network challenger to the Stage 2 cancel-risk model.

Run from the repository root (after partB_cancel.py):  PYTHONPATH=. python scripts/partB_neural.py
Uses the SAME fitted preprocessing as the saved Stage 2 pipeline. The test set is used only
for the final comparison; early stopping and the MLP threshold use the validation part of train.
"""
import copy
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import SEED, load_split
from src.report_utils import show

TARGET = "cancelled"
COST_FN, COST_FP = 120, 15
WEIGHTS_PATH = "models/cancel_mlp.pt"
BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8

torch.manual_seed(SEED)
np.random.seed(SEED)


class CancelMLP(nn.Module):
    """input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1)."""

    def __init__(self, n_inputs):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)          # no batch norm, no ReLU on the output
        self.relu = nn.ReLU()
        for layer in [self.fc1, self.fc2, self.out]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)        # logits


def cost_per_1000(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000


def best_threshold(y_true, proba):
    """Cost sweep 0.05..0.95 (step 0.01); returns the cheapest threshold."""
    ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cost_per_1000(y_true, (proba >= t).astype(int)) for t in ts]
    return float(ts[int(np.argmin(costs))])


def logits_of(model, X):
    model.eval()
    with torch.no_grad():                    # evaluation without gradient tracking
        return model(X)


# ------------------------------------------------------------------ data: Stage 2 preprocessing
train, test = load_split()
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
prep = stage2[:-1]                           # build_features + fitted ColumnTransformer (fitted on train)

fit_df, val_df = train_test_split(train, test_size=0.2, random_state=SEED, stratify=train[TARGET])
to_tensor = lambda df: torch.tensor(np.asarray(prep.transform(df), dtype=np.float32))
X_fit, X_val, X_test = to_tensor(fit_df), to_tensor(val_df), to_tensor(test)
y_fit = torch.tensor(fit_df[TARGET].to_numpy(), dtype=torch.float32)
y_val, y_test = val_df[TARGET].to_numpy(), test[TARGET].to_numpy()
n_inputs = X_fit.shape[1]
print(f"Inputs: {n_inputs} preprocessed features | fit rows {len(X_fit)}, validation rows {len(X_val)}")

# ------------------------------------------------------------------ task 17: model + parameter count
model = CancelMLP(n_inputs)
by_formula = (n_inputs * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_numel = sum(p.numel() for p in model.parameters())
print(f"Parameters by formula: ({n_inputs}*64+64) + (64*32+32) + (32*1+1) + 2*64 + 2*32 = {by_formula}")
print(f"Parameters by numel:   {by_numel}")
assert by_formula == by_numel
print(model)

# ------------------------------------------------------------------ task 18-20: loss, optimiser, loop
n_pos = int(fit_df[TARGET].sum())
pos_weight = torch.tensor((len(fit_df) - n_pos) / n_pos)       # negatives / positives
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)        # weighted BCE on logits
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(X_fit, y_fit), batch_size=BATCH, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))
print(f"pos_weight = {pos_weight.item():.4f}")

history, best_ap, best_epoch, waited = [], -1.0, 0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                # 1. zero the gradients
        logits = model(xb)                   # 2. forward pass
        loss = loss_fn(logits, yb)           # 3. loss
        loss.backward()                      # 4. backward pass
        optimizer.step()                     # 5. optimiser step
        total += loss.item() * len(xb)
    val_ap = average_precision_score(y_val, torch.sigmoid(logits_of(model, X_val)).numpy())
    lr_now = optimizer.param_groups[0]["lr"]
    history.append({"epoch": epoch, "train_loss": total / len(X_fit), "val_pr_auc": val_ap, "lr": lr_now})
    scheduler.step(val_ap)
    if val_ap > best_ap:
        best_ap, best_epoch, waited = val_ap, epoch, 0
        best_state = copy.deepcopy(model.state_dict())        # keep the best weights in memory
        torch.save(best_state, WEIGHTS_PATH)                  # ... and on disk
    else:
        waited += 1
        if waited >= PATIENCE:
            print(f"Early stopping at epoch {epoch}: no improvement for {PATIENCE} epochs")
            break
show("Epoch table (lr = learning rate used during the epoch)", pd.DataFrame(history), digits=5)
print(f"Best epoch {best_epoch}, best validation PR-AUC {best_ap:.4f}")

# Put the best weights back into the trained model, reload the file into a FRESH model, compare.
model.load_state_dict(best_state)
reloaded = CancelMLP(n_inputs)
reloaded.load_state_dict(torch.load(WEIGHTS_PATH))
diff = (logits_of(reloaded, X_val) - logits_of(model, X_val)).abs().max().item()
assert diff < 1e-6
print(f"Checkpoint reload: max |logit difference| on validation = {diff:.2e} (asserted < 1e-6)")

# ------------------------------------------------------------------ task 21: comparison on the test set
mlp_val_proba = torch.sigmoid(logits_of(reloaded, X_val)).numpy()
mlp_threshold = best_threshold(y_val, mlp_val_proba)       # chosen on validation, never on test
mlp_test = torch.sigmoid(logits_of(reloaded, X_test)).numpy()
lr_test = stage2.predict_proba(test)[:, 1]
rows = []
for name, proba, t, how in [("Stage 2 logistic regression", lr_test, stage2_threshold, "train OOF cost"),
                            ("MLP 64-32", mlp_test, mlp_threshold, "validation cost")]:
    pred = (proba >= t).astype(int)
    rows.append({"model": name, "threshold": t, "threshold_from": how,
                 "pr_auc": average_precision_score(y_test, proba), "recall": recall_score(y_test, pred),
                 "precision": precision_score(y_test, pred, zero_division=0),
                 "cost_per_1000": cost_per_1000(y_test, pred)})
show("Test-set comparison at each model's cost-chosen threshold", pd.DataFrame(rows))
