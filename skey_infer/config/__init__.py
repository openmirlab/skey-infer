"""Runtime metadata for the bundled S-KEY checkpoint."""
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

def checkpoint_entry():
    with Path(__file__).with_name("checkpoints.toml").open("rb") as handle:
        return tomllib.load(handle)["models"]["skey"]
