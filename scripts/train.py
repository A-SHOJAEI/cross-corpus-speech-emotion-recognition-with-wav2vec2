"""Train speech emotion recognition models with cross-corpus evaluation."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from speech_emotion.utils.config import load_config
from speech_emotion.data.preprocessing import parse_ravdess, parse_cremad, get_speaker_groups, UNIFIED_EMOTIONS
from speech_emotion.data.loader import create_dataloaders
from speech_emotion.training.trainer import Trainer
from speech_emotion.evaluation.metrics import compute_metrics, aggregate_fold_results, save_results


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights."""
    classes = np.arange(num_classes)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return torch.tensor(weights, dtype=torch.float32)


def run_cross_validation(
    df: pd.DataFrame, config, trainer: Trainer, experiment_name: str
) -> dict:
    """Run speaker-independent 5-fold cross-validation."""
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment_name} (5-fold speaker-independent CV)")
    print(f"Dataset size: {len(df)} samples")
    print(f"{'='*60}")

    speaker_groups = get_speaker_groups(df)
    df["group"] = df["speaker"].map(speaker_groups)

    gkf = GroupKFold(n_splits=config.data.n_folds)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["group"])):
        print(f"\n--- Fold {fold+1}/{config.data.n_folds} ---")
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        print(f"  Train: {len(train_df)} | Val: {len(val_df)}")

        class_weights = compute_weights(train_df["label"].values, config.data.num_classes)
        train_loader, val_loader = create_dataloaders(train_df, val_df, config)

        model = trainer.build_model()
        result = trainer.train(
            model, train_loader, val_loader,
            class_weights=class_weights,
            experiment_name=f"{experiment_name}_fold{fold}",
        )

        # Final evaluation on val set
        val_metrics = evaluate_model(model, val_loader, trainer.device, config)
        val_metrics["training_history"] = result["history"]
        fold_results.append(val_metrics)

        print(f"  Fold {fold+1} F1: {val_metrics['weighted_f1']:.4f}")

        # Save checkpoint
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / f"{experiment_name}_fold{fold}.pt")

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    aggregated = aggregate_fold_results(fold_results)
    print(f"\n{experiment_name} — Mean F1: {aggregated['weighted_f1']['mean']:.4f} "
          f"(+/- {aggregated['weighted_f1']['std']:.4f})")

    return aggregated


def run_cross_corpus(
    train_df: pd.DataFrame, test_df: pd.DataFrame, config, trainer: Trainer, experiment_name: str
) -> dict:
    """Train on one corpus, test on another."""
    print(f"\n{'='*60}")
    print(f"Experiment: {experiment_name} (cross-corpus)")
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"{'='*60}")

    class_weights = compute_weights(train_df["label"].values, config.data.num_classes)
    train_loader, test_loader = create_dataloaders(train_df, test_df, config)

    model = trainer.build_model()
    result = trainer.train(
        model, train_loader, test_loader,
        class_weights=class_weights,
        experiment_name=experiment_name,
    )

    # Final evaluation
    metrics = evaluate_model(model, test_loader, trainer.device, config)
    metrics["training_history"] = result["history"]

    print(f"\n{experiment_name} — F1: {metrics['weighted_f1']:.4f}")

    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"{experiment_name}.pt")

    del model
    torch.cuda.empty_cache()

    return metrics


@torch.no_grad()
def evaluate_model(model, loader, device, config) -> dict:
    """Run evaluation and compute metrics."""
    from torch.amp import autocast

    model.eval()
    all_preds = []
    all_labels = []

    for waveforms, labels in loader:
        waveforms = waveforms.to(device)
        with autocast("cuda", enabled=config.training.amp):
            logits = model(waveforms)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    return compute_metrics(np.array(all_labels), np.array(all_preds))


def main():
    config_path = project_root / "configs" / "default.yaml"
    config = load_config(str(config_path))
    set_seed(config.training.seed)

    print("Loading datasets...")
    ravdess_df = parse_ravdess(str(project_root / config.data.ravdess_dir))
    cremad_df = parse_cremad(str(project_root / config.data.cremad_dir))

    if len(ravdess_df) == 0 or len(cremad_df) == 0:
        print("ERROR: No data found. Run scripts/download_data.py first.")
        sys.exit(1)

    combined_df = pd.concat([ravdess_df, cremad_df], ignore_index=True)
    print(f"\nTotal: {len(combined_df)} samples ({len(ravdess_df)} RAVDESS + {len(cremad_df)} CREMA-D)")
    print(f"Emotions: {combined_df['emotion'].value_counts().to_dict()}")

    trainer = Trainer(config)
    all_results = {}
    start_time = time.time()

    # Experiment 1: RAVDESS 5-fold CV
    all_results["ravdess_cv"] = run_cross_validation(
        ravdess_df, config, trainer, "ravdess_cv"
    )

    # Experiment 2: CREMA-D 5-fold CV
    all_results["cremad_cv"] = run_cross_validation(
        cremad_df, config, trainer, "cremad_cv"
    )

    # Experiment 3: RAVDESS → CREMA-D (cross-corpus)
    all_results["ravdess_to_cremad"] = run_cross_corpus(
        ravdess_df, cremad_df, config, trainer, "ravdess_to_cremad"
    )

    # Experiment 4: CREMA-D → RAVDESS (cross-corpus)
    all_results["cremad_to_ravdess"] = run_cross_corpus(
        cremad_df, ravdess_df, config, trainer, "cremad_to_ravdess"
    )

    # Experiment 5: Combined 5-fold CV
    all_results["combined_cv"] = run_cross_validation(
        combined_df, config, trainer, "combined_cv"
    )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"All experiments completed in {elapsed/3600:.1f} hours")
    print(f"{'='*60}")

    # Save all results
    results_dir = Path(config.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    save_results(all_results, str(results_dir / "all_results.json"))

    # Print summary table
    print("\n" + "=" * 70)
    print(f"{'Experiment':<25} {'Weighted F1':>12} {'Accuracy':>12}")
    print("-" * 70)
    for name, result in all_results.items():
        if "weighted_f1" in result and isinstance(result["weighted_f1"], dict):
            f1 = f"{result['weighted_f1']['mean']:.4f} +/- {result['weighted_f1']['std']:.4f}"
            acc = f"{result['accuracy']['mean']:.4f} +/- {result['accuracy']['std']:.4f}"
        else:
            f1 = f"{result['weighted_f1']:.4f}"
            acc = f"{result['accuracy']:.4f}"
        print(f"{name:<25} {f1:>12} {acc:>12}")
    print("=" * 70)


if __name__ == "__main__":
    main()
