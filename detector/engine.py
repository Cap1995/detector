# detector/engine.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict
import math
from .metrics import compute_features

@dataclass
class Criterion:
    key: str
    weight: float
    threshold: float
    direction: str  # "above" | "below"

@dataclass
class DetectorConfig:
    criteria: List[Criterion]
    use_perplexity: bool = False
    perplexity_model: str = "gpt2"
    max_score: float = 100.0

def score_text(text: str, cfg: DetectorConfig) -> Tuple[float, Dict[str, float], Dict[str, bool]]:
    feats = compute_features(text)
    raw_points = 0.0
    max_points = sum(abs(c.weight) for c in cfg.criteria if c.weight != 0)
    triggers: Dict[str, bool] = {}

    for c in cfg.criteria:
        val = feats.get(c.key, float("nan"))
        triggered = False
        if not math.isnan(val):
            if c.direction == "above":
                triggered = (val > c.threshold)
            elif c.direction == "below":
                triggered = (val < c.threshold)
        if triggered:
            raw_points += c.weight
        triggers[c.key] = triggered

    score = 0.0 if max_points == 0 else max(0.0, min(100.0, (raw_points / max_points) * 100.0))
    return score, feats, triggers
