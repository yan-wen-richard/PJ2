import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".matplotlib"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from data.loaders import get_cifar_loader
from models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters


PROJECT_2_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = PROJECT_2_DIR / "sec1_CIFAR10" / "data"
DEFAULT_SAVE_DIR = SCRIPT_DIR / "saved_models"


def parse_learning_rates(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def set_random_seeds(seed=2020):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def flatten_loss(losses):
    return np.array([loss for epoch_losses in losses for loss in epoch_losses], dtype=np.float64)


def compute_max_grad_diff_over_distance(grads_by_epoch):
    flat_grads = []
    for epoch_grads in grads_by_epoch:
        if not epoch_grads:
            continue
        flat_grads.append(np.concatenate([grad.reshape(-1) for grad in epoch_grads]))

    max_ratio = 0.0
    for i in range(len(flat_grads)):
        for j in range(i + 1, len(flat_grads)):
            diff = np.linalg.norm(flat_grads[i] - flat_grads[j])
            max_ratio = max(max_ratio, diff / (j - i))
    return float(max_ratio)


def format_lr(lr):
    return f"lr_{lr:.0e}"


def slugify_model_name(model_name):
    return model_name.lower().replace("+", " plus ").replace("-", " ").replace("/", " ").split()


def build_experiment_id(model_name, lr):
    model_slug = "_".join(slugify_model_name(model_name))
    return f"{model_slug}_{format_lr(lr)}"


def get_run_dir(save_dir, model_name, lr):
    return save_dir / model_name / format_lr(lr)


def save_npy(save_dir, arr, metric):
    path = save_dir / f"{metric}.npy"
    np.save(path, np.array(arr, dtype=object), allow_pickle=True)
    return path


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / total, 100.0 * correct / total


def train_one_model(model, optimizer, train_loader, val_loader, criterion, device, epochs, save_path):
    model.to(device)
    losses_by_epoch = []
    train_loss_by_epoch = []
    grads_by_epoch = []
    val_loss_by_epoch = []
    val_acc_by_epoch = []
    epoch_times = []
    best_acc = -1.0
    best_epoch = -1

    for epoch in tqdm(range(epochs), desc="epochs", leave=False):
        epoch_start = time.perf_counter()
        model.train()
        epoch_losses = []
        epoch_grads = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()

            if hasattr(model, "classifier") and isinstance(model.classifier[-1], nn.Linear):
                epoch_grads.append(model.classifier[-1].weight.grad.detach().cpu().numpy().copy())

            optimizer.step()
            epoch_losses.append(float(loss.item()))

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        losses_by_epoch.append(epoch_losses)
        train_loss_by_epoch.append(float(np.mean(epoch_losses)))
        grads_by_epoch.append(epoch_grads)
        val_loss_by_epoch.append(float(val_loss))
        val_acc_by_epoch.append(float(val_acc))
        epoch_times.append(float(time.perf_counter() - epoch_start))

        if val_acc > best_acc:
            best_acc = float(val_acc)
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)

    return {
        "losses": losses_by_epoch,
        "train_loss": train_loss_by_epoch,
        "val_loss": val_loss_by_epoch,
        "val_acc": val_acc_by_epoch,
        "grads": grads_by_epoch,
        "epoch_times": epoch_times,
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "max_grad_diff_over_distance": compute_max_grad_diff_over_distance(grads_by_epoch),
    }


def make_envelope(curves):
    min_len = min(len(curve) for curve in curves)
    trimmed = np.stack([curve[:min_len] for curve in curves], axis=0)
    return trimmed.min(axis=0), trimmed.max(axis=0)


def plot_metric_curves(save_dir, results, metric_key, ylabel, filename):
    plt.figure(figsize=(9, 5))
    for key, payload in results.items():
        prefix = payload["prefix"]
        lr = payload["lr"]
        label = f"{prefix.upper()} lr={lr:.0e}"
        plt.plot(payload[metric_key], label=label, linewidth=1.8)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_dir / filename, dpi=180)
    plt.close()


def plot_loss_landscape(save_dir, grouped_losses):
    plt.figure(figsize=(9, 5))
    colors = {"vgg": "#b6423c", "bn": "#2d6f9f"}
    labels = {"vgg": "VGG-A without BN", "bn": "VGG-A with BN"}

    for prefix in ("vgg", "bn"):
        curves = grouped_losses[prefix]
        min_curve, max_curve = make_envelope(curves)
        steps = np.arange(len(min_curve))
        plt.plot(steps, min_curve, color=colors[prefix], linewidth=1.5, alpha=0.9)
        plt.plot(steps, max_curve, color=colors[prefix], linewidth=1.5, alpha=0.9)
        plt.fill_between(steps, min_curve, max_curve, color=colors[prefix], alpha=0.18, label=labels[prefix])

    plt.xlabel("Training step")
    plt.ylabel("Training loss envelope over learning rates")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "loss_landscape.png", dpi=180)
    plt.close()


def write_summary(save_dir, config, rows):
    summary_path = save_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"config": config, "results": rows}, f, ensure_ascii=False, indent=2)

    metrics_summary_path = save_dir / "metrics_summary.json"
    best_overall = max(rows, key=lambda row: row["best_val_acc"]) if rows else None
    grouped = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)
    best_by_model = {
        model_name: max(model_rows, key=lambda row: row["best_val_acc"])
        for model_name, model_rows in grouped.items()
    }
    with open(metrics_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_group": "sec2_vgg_bn_comparison",
                "best_overall": best_overall,
                "best_by_model": best_by_model,
                "runs": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    experiment_config_path = save_dir / "experiment_config.json"
    with open(experiment_config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    csv_path = save_dir / "metrics_table.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment_id",
                "model",
                "learning_rate",
                "best_val_acc",
                "best_epoch",
                "final_val_acc",
                "final_train_loss",
                "final_val_loss",
                "max_grad_diff_over_distance",
                "train_seconds",
                "parameters",
                "artifact_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_run_metadata(run_dir, experiment_config, metrics_summary):
    with open(run_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, ensure_ascii=False, indent=2)
    with open(run_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, ensure_ascii=False, indent=2)


def run(args):
    save_dir = Path(args.save_dir).resolve()
    data_root = Path(args.data_root).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir = save_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    criterion = nn.CrossEntropyLoss()
    learning_rates = parse_learning_rates(args.learning_rates)

    train_loader = get_cifar_loader(
        root=str(data_root),
        train=True,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        n_items=args.train_items,
        download=False,
    )
    val_loader = get_cifar_loader(
        root=str(data_root),
        train=False,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        n_items=args.val_items,
        download=False,
    )

    config = {
        "experiment_group": "sec2_vgg_bn_comparison",
        "data_root": str(data_root),
        "save_dir": str(save_dir),
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_items": len(train_loader.dataset),
        "val_items": len(val_loader.dataset),
        "learning_rates": learning_rates,
        "optimizer": "Adam",
        "seed": args.seed,
    }
    print(json.dumps(config, ensure_ascii=False, indent=2))

    model_specs = [
        ("vgg", "VGG-A without BN", VGG_A),
        ("bn", "VGG-A with BN", VGG_A_BatchNorm),
    ]
    all_results = {}
    grouped_losses = {"vgg": [], "bn": []}
    summary_rows = []

    for lr in learning_rates:
        for prefix, model_name, model_cls in model_specs:
            set_random_seeds(args.seed)
            model = model_cls()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            run_dir = get_run_dir(save_dir, model_name, lr)
            run_dir.mkdir(parents=True, exist_ok=True)
            model_path = run_dir / "best_model.pt"
            experiment_id = build_experiment_id(model_name, lr)

            print(f"\n[Training] {model_name}, lr={lr:.0e}")
            start = time.perf_counter()
            result = train_one_model(
                model=model,
                optimizer=optimizer,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                epochs=args.epochs,
                save_path=model_path,
            )
            elapsed = time.perf_counter() - start

            save_npy(run_dir, result["losses"], "loss")
            save_npy(run_dir, result["train_loss"], "train_loss")
            save_npy(run_dir, result["val_loss"], "val_loss")
            save_npy(run_dir, result["val_acc"], "acc")
            np.save(run_dir / "maxgraddist.npy", np.array([result["max_grad_diff_over_distance"]]))

            key = f"{prefix}_{lr:.0e}"
            all_results[key] = {
                "prefix": prefix,
                "name": model_name,
                "lr": lr,
                "train_loss": result["train_loss"],
                "val_loss": result["val_loss"],
                "val_acc": result["val_acc"],
            }
            grouped_losses[prefix].append(flatten_loss(result["losses"]))

            row = {
                "experiment_id": experiment_id,
                "model": model_name,
                "learning_rate": f"{lr:.0e}",
                "best_val_acc": round(result["best_acc"], 4),
                "best_epoch": result["best_epoch"],
                "final_val_acc": round(result["val_acc"][-1], 4),
                "final_train_loss": round(result["train_loss"][-1], 6),
                "final_val_loss": round(result["val_loss"][-1], 6),
                "max_grad_diff_over_distance": round(result["max_grad_diff_over_distance"], 6),
                "train_seconds": round(elapsed, 2),
                "parameters": int(get_number_of_parameters(model)),
                "artifact_dir": str(run_dir),
            }
            summary_rows.append(row)
            experiment_config = {
                "experiment": {
                    "id": experiment_id,
                },
                "model": {
                    "class_name": model_cls.__name__,
                    "kwargs": {
                        "inp_ch": 3,
                        "num_classes": 10,
                        "init_weights": True,
                    },
                    "batch_norm": prefix == "bn",
                },
                "optimizer": {
                    "class_name": "adam",
                    "lr": lr,
                    "weight_decay": 0.0,
                },
                "criterion": {
                    "class_name": "cross_entropy",
                },
                "dataset": {
                    "name": "CIFAR10",
                    "data_root": str(data_root),
                    "train_items": len(train_loader.dataset),
                    "val_items": len(val_loader.dataset),
                },
                "run": {
                    "batch_size": args.batch_size,
                    "num_epochs": args.epochs,
                    "num_workers": args.num_workers,
                    "device": str(device),
                    "seed": args.seed,
                    "learning_rate": lr,
                },
            }
            metrics_summary = {
                "experiment_id": experiment_id,
                "model_name": model_name,
                "model_parameters": int(get_number_of_parameters(model)),
                "learning_rate": lr,
                "best_epoch": result["best_epoch"],
                "best_validation_accuracy": round(result["best_acc"] / 100.0, 6),
                "best_validation_accuracy_pct": round(result["best_acc"], 4),
                "final_train_loss": round(result["train_loss"][-1], 6),
                "final_validation_loss": round(result["val_loss"][-1], 6),
                "final_validation_accuracy": round(result["val_acc"][-1] / 100.0, 6),
                "final_validation_accuracy_pct": round(result["val_acc"][-1], 4),
                "max_grad_diff_over_distance": round(result["max_grad_diff_over_distance"], 6),
                "epoch_times": [round(epoch_time, 6) for epoch_time in result["epoch_times"]],
                "avg_epoch_time": round(float(np.mean(result["epoch_times"])), 6),
                "train_seconds": round(elapsed, 2),
                "step_count": int(sum(len(epoch_losses) for epoch_losses in result["losses"])),
            }
            write_run_metadata(run_dir, experiment_config, metrics_summary)
            print(json.dumps(row, ensure_ascii=False))

    plot_metric_curves(comparison_dir, all_results, "train_loss", "Training loss", "train_loss_curves.png")
    plot_metric_curves(comparison_dir, all_results, "val_acc", "Validation accuracy (%)", "val_accuracy_curves.png")
    plot_loss_landscape(comparison_dir, grouped_losses)
    write_summary(comparison_dir, config, summary_rows)

    print(f"\n[Saved] {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train VGG-A with/without BatchNorm on CIFAR-10.")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-items", type=int, default=5000)
    parser.add_argument("--val-items", type=int, default=1000)
    parser.add_argument("--learning-rates", default="1e-3,2e-3,1e-4,5e-4")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
