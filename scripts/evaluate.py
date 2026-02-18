"""Generate evaluation plots and analysis from training results."""

import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from speech_emotion.evaluation.analysis import (
    plot_confusion_matrix,
    plot_cross_corpus_comparison,
    plot_per_class_f1,
    plot_training_curves,
)


def main():
    results_dir = project_root / "results"
    results_file = results_dir / "all_results.json"

    if not results_file.exists():
        print("No results found. Run scripts/train.py first.")
        sys.exit(1)

    with open(results_file) as f:
        all_results = json.load(f)

    print("Generating evaluation plots...")

    # Cross-corpus comparison bar chart
    plot_cross_corpus_comparison(all_results, str(results_dir / "cross_corpus_comparison.png"))

    # Per-experiment plots
    for name, result in all_results.items():
        # Confusion matrices
        if "confusion_matrix" in result:
            cm = np.array(result["confusion_matrix"])
            plot_confusion_matrix(
                cm, f"Confusion Matrix: {name}",
                str(results_dir / f"confusion_matrix_{name}.png"),
            )

        # Per-class F1
        if "per_class_f1" in result:
            plot_per_class_f1(
                result, f"Per-Class F1: {name}",
                str(results_dir / f"per_class_f1_{name}.png"),
            )

    print(f"\nAll plots saved to {results_dir}/")


if __name__ == "__main__":
    main()
