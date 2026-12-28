"""Evaluate the last observed month, then fit the local sales achievement model."""

import argparse
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "Final Dataset.xlsx"
OUTPUT = ROOT / "server/artifacts/Sales_model.pkl"
CODES = ["PROD_CD", "SLSMAN_CD"]
FEATURES = [*CODES, "PLAN_MONTH", "TARGET_IN_EA"]
TARGET = "ACH_IN_EA"


def read_sales(workbook):
    rows = pd.read_excel(workbook, engine="openpyxl", thousands=",")
    missing = {*FEATURES, "PLAN_YEAR", TARGET} - set(rows)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for column in CODES:
        if not all(
            isinstance(v, str) and 0 < len(v.strip()) <= 32 for v in rows[column]
        ):
            raise ValueError(f"Invalid {column}")
        rows[column] = rows[column].str.strip()
    for column in ["PLAN_YEAR", "PLAN_MONTH", "TARGET_IN_EA", TARGET]:
        values = pd.to_numeric(rows[column], errors="coerce")
        if (
            values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError(f"Invalid {column}")
        if column in ("PLAN_YEAR", "PLAN_MONTH"):
            limit = 12 if column == "PLAN_MONTH" else 9999
            if not values.between(1, limit).all() or (values % 1 != 0).any():
                raise ValueError(f"Invalid {column}")
        rows[column] = values
    if (rows["TARGET_IN_EA"] > 1_000_000_000).any():
        raise ValueError("TARGET_IN_EA exceeds the prediction limit")
    return rows


def encode(rows, bundle):
    """Use the fitted category order, including for a subset of the original codes."""
    inputs = rows[FEATURES].copy()
    for field in CODES:
        codes = pd.Index(bundle[field]).get_indexer(inputs[field])
        if (codes < 0).any():
            raise ValueError(f"Unknown {field}")
        inputs[field] = codes
    return inputs.to_numpy(dtype=float)


def fit(rows):
    mappings = {key: sorted(rows[key].unique().tolist()) for key in CODES}
    model = RandomForestRegressor(
        n_estimators=32, min_samples_leaf=4, max_depth=16, random_state=42
    )
    model.fit(encode(rows, mappings), rows[TARGET].to_numpy())
    return {"version": 1, "model": model, "features": FEATURES, **mappings}


def evaluate(rows):
    period = rows["PLAN_YEAR"] * 100 + rows["PLAN_MONTH"]
    if period.nunique() < 2:
        raise ValueError("At least two distinct months are required")
    training = rows[period < period.max()]
    held_out = rows[period == period.max()]
    bundle = fit(training)
    # The form can only serve codes already present in the fitted dictionaries.
    known = held_out[CODES].isin({key: bundle[key] for key in CODES}).all(axis=1)
    batch = held_out[known]
    if batch.empty:
        raise ValueError("No held-out rows have both a known product and salesperson")
    predicted = bundle["model"].predict(encode(batch, bundle))
    actual = batch[TARGET]
    year, month = divmod(int(period.max()), 100)
    return {
        "holdout": f"{year:04d}-{month:02d}",
        "train_rows": len(training),
        "scored_rows": len(batch),
        "unknown_rows": len(held_out) - len(batch),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "target_mae": float(mean_absolute_error(actual, batch["TARGET_IN_EA"])),
    }


def train(workbook=WORKBOOK, output=OUTPUT):
    """Return out-of-time errors in units and export a separate all-history fit."""
    output = Path(output)
    if output.resolve() == Path(workbook).resolve():
        raise ValueError("Choose a model path different from the workbook")
    rows = read_sales(workbook)
    metrics = evaluate(rows)
    bundle = fit(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        metrics = train(args.workbook, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(metrics, indent=2))
    print(f"Refitted on all observed months and saved to {args.output}")


if __name__ == "__main__":
    main()
