"""Load one trusted deployment bundle. Mappings and model always come from the same fit."""
from functools import lru_cache
from pathlib import Path
import pickle

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
FEATURES = ["PROD_CD", "SLSMAN_CD", "PLAN_MONTH", "TARGET_IN_EA"]


@lru_cache(maxsize=1)
def load_bundle():
    with (ARTIFACTS / "Sales_model.pkl").open("rb") as source:
        bundle = pickle.load(source)
    if not isinstance(bundle, dict) or bundle.get("version") != 1 or bundle.get("features") != FEATURES:
        raise ValueError("Incompatible model bundle")
    model = bundle.get("model")
    if not callable(getattr(model, "predict", None)) or getattr(model, "n_features_in_", None) != 4:
        raise ValueError("Incompatible estimator")
    for key in FEATURES[:2]:
        codes = bundle.get(key)
        if (not isinstance(codes, list) or not codes
                or any(not isinstance(c, str) or not 1 <= len(c.strip()) <= 32 for c in codes)
                or codes != sorted(set(codes))):
            raise ValueError(f"Invalid fitted classes for {key}")
    return bundle


def get_PROD_CD():
    return tuple(load_bundle()["PROD_CD"])


def get_SLSMAN_CD():
    return tuple(load_bundle()["SLSMAN_CD"])
