"""Train VGG-A with and without BatchNorm and visualize optimization behavior."""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

TMP_CACHE_ROOT = Path("/private/tmp/codex_project2_cache")
(TMP_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
(TMP_CACHE_ROOT / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(TMP_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(TMP_CACHE_ROOT / "xdg"))

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from data.loaders import get_cifar_loader
from models.vgg import VGG_A, VGG_A_BatchNorm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "Project-2" / "sec1_CIFAR10" / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "Project-2" / "sec2_VGG_BatchNorm" / "saved_models" / "loss_landscape_proxy"


def resolve_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_random_seeds(seed_value=0):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def accuracy_from_logits(logits, labels):
    predictions = logits.argmax(dim=1)
    return (predictions == labels).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_items += images.size(0)
    return total_loss / max(total_items, 1), total_correct / max(total_items, 1)


def gradient_cosine_similarity(previous_grad, current_grad):
    numerator = torch.dot(previous_grad, current_grad)
    denominator = previous_grad.norm() * current_grad.norm()
    if denominator.item() == 0.0:
        return 0.0
    return (numerator / denominator).item()


def train(
    model,
    optimizer,
    criterion,
    train_loader,
    eval_loader,
    device,
    epochs_n=8,
):
    model.to(device)
    train_loss_curve = []
    train_accuracy_curve = []
    eval_loss_curve = []
    eval_accuracy_curve = []
    step_losses = []
    step_grad_norms = []
    step_grad_cosines = []
    previous_grad = None

    for _ in range(epochs_n):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_items = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()

            grad = model.classifier[-1].weight.grad.detach().flatten().cpu()
            step_losses.append(loss.item())
            step_grad_norms.append(grad.norm().item())
            if previous_grad is not None:
                step_grad_cosines.append(gradient_cosine_similarity(previous_grad, grad))
            previous_grad = grad.clone()

            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_items += images.size(0)

        train_loss_curve.append(running_loss / max(running_items, 1))
        train_accuracy_curve.append(running_correct / max(running_items, 1))
        eval_loss, eval_accuracy = evaluate(model, eval_loader, criterion, device)
        eval_loss_curve.append(eval_loss)
        eval_accuracy_curve.append(eval_accuracy)

    return {
        "train_loss_curve": train_loss_curve,
        "train_accuracy_curve": train_accuracy_curve,
        "eval_loss_curve": eval_loss_curve,
        "eval_accuracy_curve": eval_accuracy_curve,
        "step_losses": step_losses,
        "step_grad_norms": step_grad_norms,
        "step_grad_cosines": step_grad_cosines,
    }


def build_model(model_name):
    if model_name == "vgg_a":
        return VGG_A()
    if model_name == "vgg_a_bn":
        return VGG_A_BatchNorm()
    raise ValueError(f"Unknown model name: {model_name}")


def serialize_run(history, lr):
    return {
        "lr": lr,
        "final_train_loss": float(history["train_loss_curve"][-1]),
        "final_train_accuracy": float(history["train_accuracy_curve"][-1]),
        "final_eval_loss": float(history["eval_loss_curve"][-1]),
        "final_eval_accuracy": float(history["eval_accuracy_curve"][-1]),
        "best_eval_accuracy": float(max(history["eval_accuracy_curve"])),
        "step_count": len(history["step_losses"]),
    }


def moving_average(values, window=10):
    if not values:
        return []
    values = np.asarray(values, dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / window
    if len(values) < window:
        return values.tolist()
    return np.convolve(values, kernel, mode="valid").tolist()


def plot_loss_landscape(baseline_runs, bn_runs, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_losses = np.asarray([run["step_losses"] for run in baseline_runs], dtype=np.float64)
    bn_losses = np.asarray([run["step_losses"] for run in bn_runs], dtype=np.float64)
    steps = np.arange(baseline_losses.shape[1])

    plt.figure(figsize=(10, 5))
    plt.plot(steps, baseline_losses.mean(axis=0), color="#c44e52", label="VGG-A mean loss")
    plt.fill_between(
        steps,
        baseline_losses.min(axis=0),
        baseline_losses.max(axis=0),
        color="#c44e52",
        alpha=0.22,
        label="VGG-A loss band",
    )
    plt.plot(steps, bn_losses.mean(axis=0), color="#4c72b0", label="VGG-A+BN mean loss")
    plt.fill_between(
        steps,
        bn_losses.min(axis=0),
        bn_losses.max(axis=0),
        color="#4c72b0",
        alpha=0.22,
        label="VGG-A+BN loss band",
    )
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Loss landscape proxy across learning rates")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def flatten_saved_loss(loss_path):
    losses = np.load(loss_path, allow_pickle=True)
    return np.asarray([loss for epoch_losses in losses for loss in epoch_losses], dtype=np.float64)


def lr_dir_name(lr):
    return f"lr_{lr:.0e}"


def load_saved_loss_runs(saved_models_dir, learning_rates):
    saved_models_dir = Path(saved_models_dir)
    model_dirs = {
        "vgg_a": saved_models_dir / "VGG-A without BN",
        "vgg_a_bn": saved_models_dir / "VGG-A with BN",
    }
    runs = {"vgg_a": [], "vgg_a_bn": []}

    for model_key, model_dir in model_dirs.items():
        for lr in learning_rates:
            loss_path = model_dir / lr_dir_name(lr) / "loss.npy"
            if not loss_path.exists():
                raise FileNotFoundError(f"Missing saved loss file: {loss_path}")
            runs[model_key].append(
                {
                    "lr": lr,
                    "loss_path": str(loss_path),
                    "step_losses": flatten_saved_loss(loss_path).tolist(),
                }
            )

    min_step_count = min(
        len(run["step_losses"])
        for model_runs in runs.values()
        for run in model_runs
    )
    for model_runs in runs.values():
        for run in model_runs:
            run["step_losses"] = run["step_losses"][:min_step_count]
            run["step_count"] = min_step_count

    return runs


def summarize_loss_band(runs):
    losses = np.asarray([run["step_losses"] for run in runs], dtype=np.float64)
    width = losses.max(axis=0) - losses.min(axis=0)
    return {
        "step_count": int(losses.shape[1]),
        "learning_rates": [run["lr"] for run in runs],
        "mean_band_width": float(width.mean()),
        "max_band_width": float(width.max()),
        "final_band_width": float(width[-1]),
        "final_min_loss": float(losses.min(axis=0)[-1]),
        "final_max_loss": float(losses.max(axis=0)[-1]),
        "final_mean_loss": float(losses.mean(axis=0)[-1]),
        "sources": [run["loss_path"] for run in runs],
    }


def plot_loss_landscape_from_saved_losses(saved_models_dir, learning_rates, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runs = load_saved_loss_runs(saved_models_dir, learning_rates)

    plot_loss_landscape(
        runs["vgg_a"],
        runs["vgg_a_bn"],
        output_path,
    )

    summary = {
        "method": "loaded_saved_step_losses",
        "saved_models_dir": str(Path(saved_models_dir).resolve()),
        "output_path": str(output_path.resolve()),
        "vgg_a": summarize_loss_band(runs["vgg_a"]),
        "vgg_a_bn": summarize_loss_band(runs["vgg_a_bn"]),
    }
    with open(output_path.parent / "loss_landscape_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def plot_accuracy_curves(best_baseline, best_bn, output_path):
    epochs = np.arange(1, len(best_baseline["eval_accuracy_curve"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, best_baseline["train_accuracy_curve"], marker="o", color="#c44e52", label="VGG-A train")
    plt.plot(epochs, best_baseline["eval_accuracy_curve"], marker="o", linestyle="--", color="#c44e52", label="VGG-A test")
    plt.plot(epochs, best_bn["train_accuracy_curve"], marker="o", color="#4c72b0", label="VGG-A+BN train")
    plt.plot(epochs, best_bn["eval_accuracy_curve"], marker="o", linestyle="--", color="#4c72b0", label="VGG-A+BN test")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("VGG-A vs VGG-A+BN accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_gradient_stats(best_baseline, best_bn, output_path):
    baseline_norm = moving_average(best_baseline["step_grad_norms"])
    bn_norm = moving_average(best_bn["step_grad_norms"])
    baseline_cos = moving_average(best_baseline["step_grad_cosines"])
    bn_cos = moving_average(best_bn["step_grad_cosines"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(np.arange(len(baseline_norm)), baseline_norm, color="#c44e52", label="VGG-A")
    axes[0].plot(np.arange(len(bn_norm)), bn_norm, color="#4c72b0", label="VGG-A+BN")
    axes[0].set_title("Gradient norm moving average")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("L2 norm")
    axes[0].legend()

    axes[1].plot(np.arange(len(baseline_cos)), baseline_cos, color="#c44e52", label="VGG-A")
    axes[1].plot(np.arange(len(bn_cos)), bn_cos, color="#4c72b0", label="VGG-A+BN")
    axes[1].set_title("Gradient cosine similarity moving average")
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Cosine similarity")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_lr_summary(summary_rows, output_path):
    lrs = [row["lr"] for row in summary_rows["vgg_a"]]
    baseline_acc = [row["best_eval_accuracy"] for row in summary_rows["vgg_a"]]
    bn_acc = [row["best_eval_accuracy"] for row in summary_rows["vgg_a_bn"]]

    plt.figure(figsize=(8, 5))
    plt.semilogx(lrs, baseline_acc, marker="o", color="#c44e52", label="VGG-A")
    plt.semilogx(lrs, bn_acc, marker="o", color="#4c72b0", label="VGG-A+BN")
    plt.xlabel("Learning rate")
    plt.ylabel("Best test accuracy")
    plt.title("Learning rate sensitivity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--results-dir", "--save-dir", dest="results_dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--from-saved-losses", action="store_true")
    parser.add_argument("--saved-models-dir", default=str(SCRIPT_DIR / "saved_models"))
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-items", type=int, default=4096)
    parser.add_argument("--test-items", "--val-items", dest="test_items", type=int, default=2048)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[5e-4, 1e-3, 2e-3, 4e-3])
    args = parser.parse_args()

    if args.from_saved_losses:
        output_path = args.output_path
        if output_path is None:
            output_path = Path(args.saved_models_dir) / "comparison" / "loss_landscape.png"
        summary = plot_loss_landscape_from_saved_losses(
            saved_models_dir=args.saved_models_dir,
            learning_rates=args.learning_rates,
            output_path=output_path,
        )
        print(json.dumps(summary, indent=2))
        return

    ensure_dir(args.results_dir)
    device = resolve_device()
    torch.set_num_threads(max(1, min(os.cpu_count() or 1, 8)))
    set_random_seeds(args.seed)

    train_loader = get_cifar_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=True,
        shuffle=True,
        num_workers=args.num_workers,
        n_items=args.train_items,
        augment=True,
    )
    test_loader = get_cifar_loader(
        root=args.data_root,
        batch_size=args.batch_size,
        train=False,
        shuffle=False,
        num_workers=args.num_workers,
        n_items=args.test_items,
        augment=False,
    )

    criterion = nn.CrossEntropyLoss()
    run_histories = {"vgg_a": [], "vgg_a_bn": []}
    summary_rows = {"vgg_a": [], "vgg_a_bn": []}

    for model_name in ["vgg_a", "vgg_a_bn"]:
        for lr in args.learning_rates:
            set_random_seeds(args.seed)
            model = build_model(model_name)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
            history = train(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train_loader=train_loader,
                eval_loader=test_loader,
                device=device,
                epochs_n=args.epochs,
            )
            run_histories[model_name].append(history)
            summary_rows[model_name].append(serialize_run(history, lr))

    best_baseline_idx = int(np.argmax([row["best_eval_accuracy"] for row in summary_rows["vgg_a"]]))
    best_bn_idx = int(np.argmax([row["best_eval_accuracy"] for row in summary_rows["vgg_a_bn"]]))
    best_baseline = run_histories["vgg_a"][best_baseline_idx]
    best_bn = run_histories["vgg_a_bn"][best_bn_idx]

    plot_loss_landscape(
        run_histories["vgg_a"],
        run_histories["vgg_a_bn"],
        Path(args.results_dir) / "loss_landscape_comparison.png",
    )
    plot_accuracy_curves(best_baseline, best_bn, Path(args.results_dir) / "accuracy_comparison.png")
    plot_gradient_stats(best_baseline, best_bn, Path(args.results_dir) / "gradient_stability.png")
    plot_lr_summary(summary_rows, Path(args.results_dir) / "lr_sensitivity.png")

    summary = {
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_items": args.train_items,
        "test_items": args.test_items,
        "learning_rates": args.learning_rates,
        "results": summary_rows,
        "best_vgg_a": summary_rows["vgg_a"][best_baseline_idx],
        "best_vgg_a_bn": summary_rows["vgg_a_bn"][best_bn_idx],
        "gradient_stability": {
            "vgg_a_mean_grad_norm": float(np.mean(best_baseline["step_grad_norms"])),
            "vgg_a_bn_mean_grad_norm": float(np.mean(best_bn["step_grad_norms"])),
            "vgg_a_mean_grad_cosine": float(np.mean(best_baseline["step_grad_cosines"])) if best_baseline["step_grad_cosines"] else math.nan,
            "vgg_a_bn_mean_grad_cosine": float(np.mean(best_bn["step_grad_cosines"])) if best_bn["step_grad_cosines"] else math.nan,
        },
    }
    results_dir = Path(args.results_dir)
    with open(results_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(results_dir / "experiment_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment_group": "sec2_vgg_loss_landscape_proxy",
                "data_root": args.data_root,
                "results_dir": str(results_dir),
                "device": str(device),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "train_items": args.train_items,
                "test_items": args.test_items,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "learning_rates": args.learning_rates,
                "models": ["vgg_a", "vgg_a_bn"],
            },
            handle,
            indent=2,
        )
    with open(results_dir / "metrics_summary.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "experiment_group": "sec2_vgg_loss_landscape_proxy",
                "best_vgg_a": summary["best_vgg_a"],
                "best_vgg_a_bn": summary["best_vgg_a_bn"],
                "gradient_stability": summary["gradient_stability"],
                "results": summary["results"],
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
