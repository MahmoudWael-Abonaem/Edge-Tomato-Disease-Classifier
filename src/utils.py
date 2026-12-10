import yaml

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Loads configs/config.yaml and returns it as a dictionary.
def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml") as config_file:
        return yaml.safe_load(config_file)

# Resolves a config path relative to the project root directory.
def resolve_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path
