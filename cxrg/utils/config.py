from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def merge(base, updates):
    result = dict(base)
    for key, value in updates.items():
        result[key] = merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else value
    return result


def read_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    if "extends" in cfg:
        parent = path.parent / cfg.pop("extends")
        cfg = merge(read_config(parent), cfg)
    return cfg
