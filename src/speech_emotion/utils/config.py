"""Configuration utilities."""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    ravdess_dir: str = "data/ravdess"
    cremad_dir: str = "data/crema-d"
    sample_rate: int = 16000
    max_duration: float = 6.0
    emotions: List[str] = field(default_factory=lambda: [
        "angry", "disgust", "fear", "happy", "neutral", "sad"
    ])
    num_classes: int = 6
    n_folds: int = 5


@dataclass
class ModelConfig:
    backbone: str = "facebook/wav2vec2-base"
    hidden_dim: int = 768
    classifier_hidden: int = 256
    dropout: float = 0.1
    freeze_cnn: bool = True
    freeze_transformer_epochs: int = 5


@dataclass
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 30
    backbone_lr: float = 2e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    scheduler: str = "cosine"
    focal_loss_gamma: float = 2.0
    label_smoothing: float = 0.05
    amp: bool = True
    gradient_clip: float = 1.0
    seed: int = 42


@dataclass
class AugmentationConfig:
    spec_augment: bool = True
    freq_mask_param: int = 27
    time_mask_param: int = 100
    num_freq_masks: int = 1
    num_time_masks: int = 1
    time_stretch: bool = True
    time_stretch_range: List[float] = field(default_factory=lambda: [0.8, 1.2])
    noise_injection: bool = True
    noise_snr_range: List[float] = field(default_factory=lambda: [10.0, 40.0])


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from YAML file."""
    config = Config()

    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            raw = yaml.safe_load(f)

        if "data" in raw:
            for k, v in raw["data"].items():
                if hasattr(config.data, k):
                    setattr(config.data, k, v)
        if "model" in raw:
            for k, v in raw["model"].items():
                if hasattr(config.model, k):
                    setattr(config.model, k, v)
        if "training" in raw:
            for k, v in raw["training"].items():
                if hasattr(config.training, k):
                    setattr(config.training, k, v)
        if "augmentation" in raw:
            for k, v in raw["augmentation"].items():
                if hasattr(config.augmentation, k):
                    setattr(config.augmentation, k, v)
        if "output" in raw:
            config.checkpoint_dir = raw["output"].get("checkpoint_dir", config.checkpoint_dir)
            config.results_dir = raw["output"].get("results_dir", config.results_dir)

    return config
