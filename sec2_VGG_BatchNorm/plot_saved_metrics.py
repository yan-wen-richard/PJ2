import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = SCRIPT_DIR / "saved_models"
COMPARISON_DIR = SAVE_DIR / "comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIRS = {
    "VGG-A without BN": SAVE_DIR / "VGG-A without BN",
    "VGG-A with BN": SAVE_DIR / "VGG-A with BN",
}
LEARNING_RATES = ["1e-03", "1e-04", "5e-04"]
COLORS = {
    "VGG-A without BN": "#c44e52",
    "VGG-A with BN": "#4c72b0",
}


def load_epoch_batch_losses(model_name, lr_tag):
    path = MODEL_DIRS[model_name] / f"lr_{lr_tag}" / "loss.npy"
    losses = np.load(path, allow_pickle=True)
    return [np.asarray(epoch_losses, dtype=np.float64) for epoch_losses in losses]


def load_curve(model_name, lr_tag, metric_name):
    path = MODEL_DIRS[model_name] / f"lr_{lr_tag}" / f"{metric_name}.npy"
    return np.asarray(np.load(path, allow_pickle=True), dtype=np.float64)


def load_scalar(model_name, lr_tag, metric_name):
    path = MODEL_DIRS[model_name] / f"lr_{lr_tag}" / f"{metric_name}.npy"
    return float(np.load(path, allow_pickle=True)[0])


def plot_band(metric_by_model, ylabel, title, output_path):
    plt.figure(figsize=(10, 5))
    for model_name, metric_matrix in metric_by_model.items():
        metric_matrix = np.asarray(metric_matrix, dtype=np.float64)
        steps = np.arange(1, metric_matrix.shape[1] + 1)
        mean_curve = metric_matrix.mean(axis=0)
        min_curve = metric_matrix.min(axis=0)
        max_curve = metric_matrix.max(axis=0)
        plt.plot(steps, mean_curve, color=COLORS[model_name], linewidth=2.0, label=f"{model_name} mean")
        plt.fill_between(steps, min_curve, max_curve, color=COLORS[model_name], alpha=0.20, label=f"{model_name} band")

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    loss_std_by_model = {}
    acc_by_model = {}
    grad_diff_by_model = {}

    summary = {
        "learning_rates": LEARNING_RATES,
        "loss_std": {},
        "validation_accuracy": {},
        "max_grad_diff_over_distance": {},
    }

    for model_name in MODEL_DIRS:
        loss_std_matrix = []
        acc_matrix = []
        grad_values = []
        for lr_tag in LEARNING_RATES:
            epoch_batch_losses = load_epoch_batch_losses(model_name, lr_tag)
            loss_std_curve = np.asarray([epoch_losses.std() for epoch_losses in epoch_batch_losses], dtype=np.float64)
            loss_std_matrix.append(loss_std_curve)
            acc_matrix.append(load_curve(model_name, lr_tag, "acc"))
            grad_values.append(load_scalar(model_name, lr_tag, "maxgraddist"))

        loss_std_matrix = np.asarray(loss_std_matrix, dtype=np.float64)
        acc_matrix = np.asarray(acc_matrix, dtype=np.float64)
        grad_values = np.asarray(grad_values, dtype=np.float64)

        loss_std_by_model[model_name] = loss_std_matrix
        acc_by_model[model_name] = acc_matrix
        grad_diff_by_model[model_name] = grad_values

        summary["loss_std"][model_name] = {
            "mean_curve_mean": float(loss_std_matrix.mean(axis=0).mean()),
            "max_curve_peak": float(loss_std_matrix.max(axis=0).max()),
            "final_mean_std": float(loss_std_matrix.mean(axis=0)[-1]),
        }
        summary["validation_accuracy"][model_name] = {
            "best_peak": float(acc_matrix.max()),
            "mean_curve_peak": float(acc_matrix.mean(axis=0).max()),
            "final_mean_acc": float(acc_matrix.mean(axis=0)[-1]),
        }
        summary["max_grad_diff_over_distance"][model_name] = {
            lr_tag: float(value) for lr_tag, value in zip(LEARNING_RATES, grad_values)
        }

    plot_band(
        metric_by_model=loss_std_by_model,
        ylabel="Loss std within each epoch",
        title="Loss Stability Across Learning Rates",
        output_path=COMPARISON_DIR / "loss_std_fill_between.png",
    )
    plot_band(
        metric_by_model=acc_by_model,
        ylabel="Validation accuracy (%)",
        title="Validation Accuracy Band Across Learning Rates",
        output_path=COMPARISON_DIR / "val_accuracy_band.png",
    )

    x = np.arange(len(LEARNING_RATES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    vgg_vals = grad_diff_by_model["VGG-A without BN"]
    bn_vals = grad_diff_by_model["VGG-A with BN"]
    rects1 = ax.bar(x - width / 2, vgg_vals, width, label="VGG-A", color=COLORS["VGG-A without BN"], alpha=0.85)
    rects2 = ax.bar(x + width / 2, bn_vals, width, label="VGG-A+BN", color=COLORS["VGG-A with BN"], alpha=0.85)
    ax.set_ylabel("Max gradient difference / distance")
    ax.set_xlabel("Learning rate")
    ax.set_title("Maximum Gradient Difference over Distance")
    ax.set_xticks(x)
    ax.set_xticklabels(LEARNING_RATES)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for rects in (rects1, rects2):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(COMPARISON_DIR / "max_grad_diff_bar.png", dpi=200)
    plt.close(fig)

    with open(COMPARISON_DIR / "additional_metrics_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
