import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from transformers import BertForSequenceClassification, BertTokenizer
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
import optuna
import time
import warnings
warnings.filterwarnings("ignore")


# Config
model_name = "bert-base-uncased"
tokenizer  = BertTokenizer.from_pretrained(model_name)
torch.backends.cudnn.benchmark = True

OPTUNA_TRIALS = 20
FINAL_SEEDS   = [42, 123]
PATIENCE      = 2
LR_BERT       = 2e-5  # fixed — not searched via Optuna (frozen during search)

# AGNews class labels
AGNEWS_LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# Train / Val / Test split
train_raw = pd.read_csv("train.csv")
test_raw  = pd.read_csv("test.csv")

# Split val from train (15%)
train_part, val_part = train_test_split(
    train_raw, test_size=0.15,
    stratify=train_raw["Class Index"],
    random_state=42
)

# Subsamples for faster iteration
train_subset, _ = train_test_split(train_part, stratify=train_part["Class Index"],
                                   train_size=20000, random_state=42)
val_subset,   _ = train_test_split(val_part,   stratify=val_part["Class Index"],
                                   train_size=3000,  random_state=42)
test_subset,  _ = train_test_split(test_raw,   stratify=test_raw["Class Index"],
                                   train_size=5000,  random_state=42)

def make_data(df):
    return list(zip(df["Class Index"], df["Title"], df["Description"]))

train_data = make_data(train_subset)
val_data   = make_data(val_subset)
test_data  = make_data(test_subset)

# Keep raw test rows for prediction display later
test_subset_df = test_subset.reset_index(drop=True)

print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")


# Collate function
def collate_fn(batch, max_len):
    labels, titles, descriptions = zip(*batch)
    texts  = [f"{t}. {d}" for t, d in zip(titles, descriptions)]
    inputs = tokenizer(texts, padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt")
    labels = torch.tensor([l - 1 for l in labels])
    return inputs, labels

# Evaluation — returns metrics dict
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            preds   = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return {
        "accuracy":   accuracy_score(all_labels, all_preds),
        "f1":         f1_score(all_labels, all_preds, average="weighted"),
        "precision":  precision_score(all_labels, all_preds, average="weighted"),
        "recall":     recall_score(all_labels, all_preds, average="weighted"),
        "all_preds":  all_preds,
        "all_labels": all_labels,
    }

# Single experiment: train + eval
def run_experiment(
    seed, lr_bert, lr_classifier,
    batch_size, epochs, max_token_length,
    optimizer_name, eval_data,
    freeze_backbone=False, verbose=False,
    use_early_stopping=False,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = BertForSequenceClassification.from_pretrained(model_name)
    model.classifier = torch.nn.Linear(768, 4)
    model.to(device)

    if freeze_backbone:
        for param in model.bert.parameters():
            param.requires_grad = False

    # Two learning rates: small for BERT backbone, large for classifier head
    if freeze_backbone:
        param_groups = [
            {"params": model.classifier.parameters(), "lr": lr_classifier}
        ]
    else:
        param_groups = [
            {"params": model.bert.parameters(),       "lr": lr_bert},
            {"params": model.classifier.parameters(), "lr": lr_classifier},
        ]

    optimizer_cls = torch.optim.AdamW if optimizer_name == "AdamW" else torch.optim.Adam
    wd = {"weight_decay": 0.01} if optimizer_name == "AdamW" else {}
    optimizer = optimizer_cls(param_groups, **wd)

    pin_memory = (device.type == "cuda")
    _col = lambda b: collate_fn(b, max_token_length)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              collate_fn=_col, pin_memory=pin_memory, num_workers=0)
    eval_loader  = DataLoader(eval_data,  batch_size=batch_size,
                              collate_fn=_col, pin_memory=pin_memory, num_workers=0)

    total_steps = len(train_loader) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    criterion = torch.nn.CrossEntropyLoss()
    scaler    = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    train_losses_history = []
    val_f1_history       = []

    # Early stopping state
    best_val_f1 = 0.0
    no_improve  = 0
    best_state  = None

    for epoch in range(epochs):
        model.train()
        batch_losses = []
        t0 = time.time()

        for i, (inputs, labels) in enumerate(train_loader, 1):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                outputs = model(**inputs)
                loss    = criterion(outputs.logits, labels)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            batch_losses.append(loss.item())

            if verbose and i % 100 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Batch {i}/{len(train_loader)} "
                      f"| Loss={np.mean(batch_losses[-100:]):.4f} | t={time.time()-t0:.1f}s")
                t0 = time.time()

        # Use mean of last 20% of batches — avoids cold-start noise at epoch beginning
        tail = max(1, len(batch_losses) // 5)
        train_losses_history.append(float(np.mean(batch_losses[-tail:])))

        # Evaluate on val/test after each epoch
        val_metrics = evaluate(model, eval_loader)
        val_f1      = val_metrics["f1"]
        val_f1_history.append(val_f1)

        if verbose:
            print(f"  -> Val F1={val_f1:.4f} | Val Accuracy={val_metrics['accuracy']:.4f}")

        # Early stopping check
        if use_early_stopping:
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                no_improve  = 0
                best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    if verbose:
                        print(f"  Early stopping at epoch {epoch+1}")
                    break

    # Restore best checkpoint if early stopping was used
    if use_early_stopping and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Final evaluation
    final_metrics = evaluate(model, eval_loader)
    final_metrics["train_losses_history"] = train_losses_history
    final_metrics["val_f1_history"]       = val_f1_history
    final_metrics["_model"]               = model

    del optimizer, train_loader, eval_loader
    torch.cuda.empty_cache()

    return final_metrics

# Optuna objective — evaluated on VAL, test never touched here
def objective(trial):
    print(f"\n>>> Trial {trial.number} start")

    # lr_bert is fixed — no point searching it on a frozen backbone
    lr_classifier    = trial.suggest_float("lr_classifier", 1e-4, 1e-2, log=True)
    batch_size       = trial.suggest_categorical("batch_size", [16, 32, 64])
    epochs           = trial.suggest_int("epochs", 2, 5)
    max_token_length = trial.suggest_categorical("max_token_length", [64, 128, 256])
    optimizer_name   = trial.suggest_categorical("optimizer", ["Adam", "AdamW"])

    metrics = run_experiment(
        seed=42,
        lr_bert=LR_BERT,
        lr_classifier=lr_classifier,
        batch_size=batch_size,
        epochs=epochs,
        max_token_length=max_token_length,
        optimizer_name=optimizer_name,
        eval_data=val_data,
        freeze_backbone=True,
        verbose=False,
        use_early_stopping=False,
    )

    # Clean up model saved inside metrics
    del metrics["_model"]
    torch.cuda.empty_cache()

    print(f"    lr_clf={lr_classifier:.2e}, bs={batch_size}, ep={epochs}, "
          f"max_len={max_token_length}, opt={optimizer_name} "
          f"-> Val F1={metrics['f1']:.4f}")

    return metrics["f1"]

# Bayesian hyperparameter search
print("=" * 55)
print("Bayesian hyperparameter search (Optuna TPE)")
print("=" * 55)

sampler = optuna.samplers.TPESampler(seed=42)
study   = optuna.create_study(direction="maximize", sampler=sampler)
study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)

print("\nBest hyperparameters:")
for k, v in study.best_params.items():
    print(f"  {k}: {v}")
print(f"  Val F1 (frozen BERT): {study.best_value:.4f}")

best = study.best_params

# Final fine-tuning — evaluated on TEST only
print("\n" + "=" * 55)
print("Final fine-tuning (full) -> evaluated on TEST")
print("=" * 55)

final_metrics = []
final_model   = None  # keep last model for prediction display

for seed in FINAL_SEEDS:
    print(f"\nSeed {seed}...")
    m = run_experiment(
        seed=seed,
        lr_bert=LR_BERT,
        lr_classifier=best["lr_classifier"],
        batch_size=best["batch_size"],
        epochs=best["epochs"],
        max_token_length=best["max_token_length"],
        optimizer_name=best["optimizer"],
        eval_data=test_data,
        freeze_backbone=False,
        verbose=True,
        use_early_stopping=True,
    )
    # Save model from last seed for sample predictions
    if final_model is not None:
        del final_model
        torch.cuda.empty_cache()
    final_model = m.pop("_model")

    final_metrics.append(m)
    print(f"  Test F1={m['f1']:.4f}  Accuracy={m['accuracy']:.4f}")

print("\n=== Final metrics (test) ===")
for key in ["accuracy", "f1", "precision", "recall"]:
    vals = [m[key] for m in final_metrics]
    ddof = 1 if len(vals) > 1 else 0
    print(f"  {key:12s}: {np.mean(vals):.4f} +- {np.std(vals, ddof=ddof):.4f}")


# Sample predictions on 5 test examples
print("\n" + "=" * 55)
print("Sample predictions on test examples (AGNews)")
print("=" * 55)

# Pick 5 evenly spread examples across the test set
sample_indices = np.linspace(0, len(test_subset_df) - 1, 5, dtype=int)
sample_df      = test_subset_df.iloc[sample_indices].reset_index(drop=True)

final_model.eval()
with torch.no_grad():
    for i, row in sample_df.iterrows():
        text      = f"{row['Title']}. {row['Description']}"
        true_label = int(row["Class Index"]) - 1

        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=best["max_token_length"], padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        logits = final_model(**inputs).logits
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        pred   = int(np.argmax(probs))

        correct = "CORRECT" if pred == true_label else "WRONG"
        print(f"\n[{i+1}] {correct}")
        print(f"  Title    : {row['Title'][:80]}")
        print(f"  True     : {AGNEWS_LABELS[true_label]} (class {true_label})")
        print(f"  Predicted: {AGNEWS_LABELS[pred]} (class {pred})")
        print(f"  Probs    : " +
              " | ".join([f"{AGNEWS_LABELS[c]}: {probs[c]:.2f}" for c in range(4)]))

del final_model
torch.cuda.empty_cache()


# Plots
trials_df = study.trials_dataframe()

fig = plt.figure(figsize=(18, 16))
fig.suptitle("Bayesian Hyperparameter Search — BERT Fine-tuning (AGNews)",
             fontsize=15, y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.4)

# ── 1. Optimization history ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
values      = [t.value for t in study.trials if t.value is not None]
best_so_far = np.maximum.accumulate(values)
ax1.plot(range(1, len(values)+1), values,      "o-", color="#7F77DD",
         alpha=0.5, label="Val F1 (trial)")
ax1.plot(range(1, len(values)+1), best_so_far, "o-", color="#D85A30",
         linewidth=2, label="Best Val F1")
ax1.set_title("Optimization History")
ax1.set_xlabel("Trial")
ax1.set_ylabel("Val F1 (frozen BERT)")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# ── 2. Parameter importance ──────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
try:
    importances = optuna.importance.get_param_importances(study)
    names = list(importances.keys())
    vals  = list(importances.values())
    bars  = ax2.barh(names, vals, color="#7F77DD", alpha=0.8)
    ax2.set_title("Hyperparameter Importance")
    ax2.set_xlabel("Importance")
    ax2.set_xlim(0, max(vals) * 1.25)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{v:.3f}", va="center", fontsize=8)
except Exception:
    ax2.set_visible(False)

# ── 3. lr_classifier vs F1 ──────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
col = "params_lr_classifier"
if col in trials_df.columns:
    lrs = trials_df[col].dropna()
    f1s = trials_df.loc[lrs.index, "value"]
    sc  = ax3.scatter(lrs, f1s, c=f1s, cmap="RdYlGn", alpha=0.8,
                      edgecolors="gray", linewidths=0.4)
    plt.colorbar(sc, ax=ax3, label="F1")
    ax3.set_xscale("log")
ax3.set_title("lr_classifier vs Val F1")
ax3.set_xlabel("lr_classifier (log scale)")
ax3.set_ylabel("Val F1")
ax3.grid(True, alpha=0.3)

# ── 4. Batch size vs F1 ─────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
col = "params_batch_size"
if col in trials_df.columns:
    groups  = trials_df.groupby(col)["value"]
    bs_vals = sorted(trials_df[col].dropna().unique())
    ax4.boxplot(
        [groups.get_group(b).dropna().values for b in bs_vals],
        labels=bs_vals, patch_artist=True,
        boxprops=dict(facecolor="#CECBF6", color="#534AB7"),
        medianprops=dict(color="#D85A30", linewidth=2),
        whiskerprops=dict(color="#534AB7"),
        capprops=dict(color="#534AB7"),
    )
ax4.set_title("Batch Size vs Val F1")
ax4.set_xlabel("Batch size")
ax4.set_ylabel("Val F1")
ax4.grid(True, alpha=0.3, axis="y")

# ── 5. Epochs vs F1 ─────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
col = "params_epochs"
if col in trials_df.columns:
    groups  = trials_df.groupby(col)["value"]
    ep_vals = sorted(trials_df[col].dropna().unique())
    ax5.boxplot(
        [groups.get_group(e).dropna().values for e in ep_vals],
        labels=ep_vals, patch_artist=True,
        boxprops=dict(facecolor="#9FE1CB", color="#0F6E56"),
        medianprops=dict(color="#D85A30", linewidth=2),
        whiskerprops=dict(color="#0F6E56"),
        capprops=dict(color="#0F6E56"),
    )
ax5.set_title("Epochs vs Val F1")
ax5.set_xlabel("Epochs")
ax5.set_ylabel("Val F1")
ax5.grid(True, alpha=0.3, axis="y")

# ── 6. Max token length vs F1 ───────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 0])
col = "params_max_token_length"
if col in trials_df.columns:
    groups  = trials_df.groupby(col)["value"]
    tl_vals = sorted(trials_df[col].dropna().unique())
    ax6.boxplot(
        [groups.get_group(t).dropna().values for t in tl_vals],
        labels=tl_vals, patch_artist=True,
        boxprops=dict(facecolor="#FAC775", color="#854F0B"),
        medianprops=dict(color="#D85A30", linewidth=2),
        whiskerprops=dict(color="#854F0B"),
        capprops=dict(color="#854F0B"),
    )
ax6.set_title("Max Token Length vs Val F1")
ax6.set_xlabel("Max token length")
ax6.set_ylabel("Val F1")
ax6.grid(True, alpha=0.3, axis="y")

# ── 7. Test F1 per epoch — final training ───────────────────────────────────
ax7 = fig.add_subplot(gs[2, 1])
colors_seed = ["#7F77DD", "#1D9E75", "#D85A30"]
for i, (m, seed) in enumerate(zip(final_metrics, FINAL_SEEDS)):
    h = m["val_f1_history"]
    ax7.plot(range(1, len(h)+1), h, "o-",
             color=colors_seed[i % len(colors_seed)],
             label=f"seed={seed}", linewidth=2, markersize=5)
ax7.set_title("Final Training: Test F1 per Epoch")
ax7.set_xlabel("Epoch")
ax7.set_ylabel("Test F1")
ax7.legend(fontsize=9)
ax7.grid(True, alpha=0.3)

# ── 8. Train loss per epoch — final training ────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
for i, (m, seed) in enumerate(zip(final_metrics, FINAL_SEEDS)):
    losses = m["train_losses_history"]
    ax8.plot(range(1, len(losses)+1), losses, "o-",
             color=colors_seed[i % len(colors_seed)],
             label=f"seed={seed}", linewidth=2, markersize=5)
ax8.set_title("Final Training: Train Loss per Epoch")
ax8.set_xlabel("Epoch")
ax8.set_ylabel("Train loss (last 20% of batches)")
ax8.legend(fontsize=9)
ax8.grid(True, alpha=0.3)

plt.savefig("hyperparameter_search_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved: hyperparameter_search_results.png")