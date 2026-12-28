import yaml
from pathlib import Path


def load_config(path="configs/base.yaml", overrides=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for dotted, val in (overrides or {}).items():
        d = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = val
    return cfg
