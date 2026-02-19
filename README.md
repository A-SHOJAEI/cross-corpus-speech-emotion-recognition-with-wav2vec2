# Cross-Corpus Speech Emotion Recognition with Wav2Vec2

Fine-tuning **Wav2Vec2-Base** for 6-class speech emotion recognition with **cross-corpus generalization** experiments across the RAVDESS and CREMA-D datasets. Employs speaker-independent 5-fold CV, focal loss, differential learning rates, and progressive unfreezing.

## Architecture

```
Raw Waveform [B, T]
       │
       ▼
┌────────────────────────┐
│  Wav2Vec2 CNN Encoder  │  (frozen)
│  ──────────────────    │
│  Transformer Encoder   │  (progressively unfrozen after 5 epochs)
└────────────────────────┘
       │
       ▼
  Attention-Weighted      Learnable weighted mean pooling
  Mean Pooling [B, 768]   across time steps
       │
       ▼
  FC 768 → 256 → ReLU → Dropout → FC 256 → 6
       │
       ▼
  Logits [B, 6]
```

**Key design decisions:**

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Backbone | `facebook/wav2vec2-base` | Strong self-supervised speech representations |
| Pooling | Attention-weighted mean | Learns to attend to emotionally salient frames |
| Loss | Focal Loss (gamma=2, smoothing=0.05) | Handles class imbalance; label smoothing prevents overconfidence |
| Learning rate | Differential (backbone 2e-5, head 1e-3) | Fine-grained backbone adaptation with aggressive head training |
| Unfreezing | Progressive (transformer unfrozen after epoch 5) | Prevents catastrophic forgetting of pre-trained features |
| CV | 5-fold, speaker-independent | No speaker leakage between train and validation |

## Datasets

| Dataset | Utterances | Speakers | Source |
|---------|-----------|----------|--------|
| [RAVDESS](https://zenodo.org/record/1188976) | 1,440 | 24 (12F/12M) | Acted speech, North American English |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | 7,442 | 91 (43F/48M) | Acted speech, diverse demographics |

**Unified 6-class emotion mapping:** angry, disgust, fear, happy, neutral, sad

## Results

Trained on a single NVIDIA RTX 4090. 30 epochs per fold, 5-fold speaker-independent CV.

### Within-corpus (5-fold CV)

| Experiment | Accuracy | Weighted F1 | Macro F1 |
|------------|----------|-------------|----------|
| RAVDESS | 77.6 ± 3.5% | 77.5 ± 3.3% | 78.2 ± 3.0% |
| CREMA-D | 75.7 ± 3.6% | 75.7 ± 3.5% | 75.8 ± 3.5% |
| Combined | 76.3 ± 2.9% | 76.2 ± 2.9% | 76.2 ± 2.9% |

### Cross-corpus transfer (zero-shot)

| Train → Test | Accuracy | Weighted F1 | Macro F1 |
|-------------|----------|-------------|----------|
| RAVDESS → CREMA-D | 49.6% | 49.1% | 48.7% |
| CREMA-D → RAVDESS | 57.1% | 56.0% | 53.9% |

### Per-class F1 (RAVDESS CV)

| Emotion | F1 |
|---------|----|
| Angry | 0.901 |
| Disgust | 0.871 |
| Neutral | 0.787 |
| Happy | 0.776 |
| Fear | 0.747 |
| Sad | 0.610 |

## Installation

```bash
git clone https://github.com/A-SHOJAEI/cross-corpus-speech-emotion-recognition-with-wav2vec2.git
cd cross-corpus-speech-emotion-recognition-with-wav2vec2

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Download data

```bash
python scripts/download_data.py
```

Downloads RAVDESS from Zenodo and CREMA-D audio from GitHub (~1.7 GB total).

### Train

```bash
python scripts/train.py
```

Runs all 5 experiments defined in `configs/default.yaml`:
1. RAVDESS 5-fold CV
2. CREMA-D 5-fold CV
3. Combined 5-fold CV
4. RAVDESS → CREMA-D cross-corpus
5. CREMA-D → RAVDESS cross-corpus

### Evaluate

```bash
python scripts/evaluate.py
```

Generates confusion matrices, cross-corpus comparison plots, and per-class F1 bar charts from saved results.

### Predict on a single audio file

```bash
python scripts/predict.py --audio path/to/speech.wav --checkpoint checkpoints/ravdess_cv_fold0.pt
```

## Project Structure

```
├── configs/
│   └── default.yaml              # All hyperparameters and experiment definitions
├── scripts/
│   ├── download_data.py          # Dataset download (Zenodo + GitHub)
│   ├── train.py                  # Full training pipeline (5 experiments)
│   ├── evaluate.py               # Result visualization
│   └── predict.py                # Single-file inference
├── src/speech_emotion/
│   ├── data/
│   │   ├── loader.py             # Waveform dataset + augmentation (noise, stretch)
│   │   └── preprocessing.py      # RAVDESS/CREMA-D parsing, emotion mapping, CV splits
│   ├── models/
│   │   ├── model.py              # Wav2Vec2EmotionClassifier
│   │   └── components.py         # FocalLoss with label smoothing
│   ├── training/
│   │   └── trainer.py            # Training loop (AMP, differential LR, progressive unfreeze)
│   ├── evaluation/
│   │   ├── metrics.py            # Accuracy, F1, precision, recall (per-fold aggregation)
│   │   └── analysis.py           # Confusion matrices, comparison plots
│   └── utils/
│       └── config.py             # Dataclass-based YAML config
├── tests/
│   └── test_model.py             # Unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## References

- Baevski, A., et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS.
- Livingstone, S. R. & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLOS ONE.
- Cao, H., et al. (2014). *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.* IEEE TAC.
- Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.

## License

MIT
