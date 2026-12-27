from math import isfinite
from pathlib import Path

import yaml


def load_config():
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(path.read_text())
    validate_config(config)
    return config


def validate_config(config):
    def valid_number(value):
        return type(value) in (float, int) and isfinite(value) and value >= 0

    if not valid_number(config.get("guidance_scale")):
        raise ValueError("guidance_scale must be a finite nonnegative number")
    index = config.get("block_index")
    if type(index) is not int or not 0 <= index < 30:
        raise ValueError("block_index must be an integer from 0 to 29 for CogVideoX-2B")
    weights = config.get("timestep_weighting")
    if not isinstance(weights, list) or len(weights) != 10 or not all(map(valid_number, weights)):
        raise ValueError("timestep_weighting must contain 10 finite nonnegative weights")
