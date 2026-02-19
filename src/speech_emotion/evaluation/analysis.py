"""Visualization and analysis utilities."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    output_path: str,
    normalize: bool = True,
):
    """Plot confusion matrix heatmap."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm, row_sums, where=row_sums != 0, out=np.zeros_like(cm, dtype=float))
    else:
        cm_plot = cm.astype(float)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=EMOTION_NAMES,
        yticklabels=EMOTION_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_training_curves(history: Dict, output_path: str):
    """Plot training loss and validation metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_f1"], color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Weighted F1")
    axes[1].set_title("Validation F1 Score")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_acc"], color="orange")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Validation Accuracy")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_cross_corpus_comparison(all_results: Dict, output_path: str):
    """Plot bar chart comparing cross-corpus experiments."""
    experiments = []
    f1_means = []
    f1_stds = []

    for name, result in all_results.items():
        experiments.append(name.replace("_", "\n"))
        if "weighted_f1" in result and isinstance(result["weighted_f1"], dict):
            f1_means.append(result["weighted_f1"]["mean"])
            f1_stds.append(result["weighted_f1"]["std"])
        elif "weighted_f1" in result:
            f1_means.append(result["weighted_f1"])
            f1_stds.append(0.0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(experiments, f1_means, yerr=f1_stds, capsize=5, color=sns.color_palette("muted", len(experiments)))
    ax.set_ylabel("Weighted F1 Score")
    ax.set_title("Cross-Corpus Speech Emotion Recognition Results")
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, mean in zip(bars, f1_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{mean:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_per_class_f1(results: Dict, title: str, output_path: str):
    """Plot per-class F1 scores."""
    if "per_class_f1" not in results:
        return

    per_class = results["per_class_f1"]
    emotions = list(per_class.keys())

    if isinstance(list(per_class.values())[0], dict):
        means = [per_class[e]["mean"] for e in emotions]
        stds = [per_class[e]["std"] for e in emotions]
    else:
        means = [per_class[e] for e in emotions]
        stds = [0.0] * len(emotions)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(emotions, means, yerr=stds, capsize=5, color=sns.color_palette("Set2", len(emotions)))
    ax.set_ylabel("F1 Score")
    ax.set_title(title)
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{mean:.2f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")
