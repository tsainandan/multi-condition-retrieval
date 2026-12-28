"""Read a config file, filling in anything it leaves out from its base file."""

from pathlib import Path

import yaml


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if "base" in config:
        config = load_config(path.with_name(config.pop("base"))) | config
    return config
