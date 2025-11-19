"""Configuration utilities for Tune2Stream projects."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DataConfig:
    raw_dir: Path = Path("data/raw")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    session_max_gap_minutes: int = 30
    min_session_length: int = 2


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "cuda"
    epochs: int = 10
    batch_size: int = 256
    learning_rate: float = 1e-3
    num_workers: int = 4
    checkpoint_dir: Path = Path("data/processed/models")


@dataclass
class EvaluationConfig:
    metrics: tuple[str, ...] = ("recall@10", "ndcg@10")
    rerankers: tuple[str, ...] = ()
    fairness_metrics: tuple[str, ...] = ()


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "data": self.data.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "extras": self.extras,
        }


def load_config(path: Path | str, overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    """Load a YAML config and apply optional overrides."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    overrides = overrides or {}

    data_cfg = {**payload.get("data", {}), **overrides.get("data", {})}
    training_cfg = {**payload.get("training", {}), **overrides.get("training", {})}
    evaluation_cfg = {**payload.get("evaluation", {}), **overrides.get("evaluation", {})}
    extras = {**payload.get("extras", {}), **overrides.get("extras", {})}

    return ExperimentConfig(
        data=DataConfig(**_normalize_paths(data_cfg)),
        training=TrainingConfig(**_normalize_paths(training_cfg)),
        evaluation=EvaluationConfig(**evaluation_cfg),
        extras=extras,
    )


def _normalize_paths(config_section: Dict[str, Any]) -> Dict[str, Any]:
    """Convert string paths to ``Path`` objects where appropriate."""
    normalized: Dict[str, Any] = {}
    for key, value in config_section.items():
        if key.endswith("_dir") and isinstance(value, str):
            normalized[key] = Path(value)
        else:
            normalized[key] = value
    return normalized
