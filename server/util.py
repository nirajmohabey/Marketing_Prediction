"""Read the deployment's fixed feature dictionaries once."""

from functools import lru_cache
import json
from pathlib import Path


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


@lru_cache(maxsize=2)
def _codes(name):
    with (ARTIFACTS / f"{name}.json").open(encoding="utf-8") as file:
        return tuple(json.load(file)[name])


def get_SLSMAN_CD():
    return _codes("SLSMAN_CD")


def get_PROD_CD():
    return _codes("PROD_CD")
