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


def period_of(rows):
    return (rows["PLAN_YEAR"] * 100 + rows["PLAN_MONTH"]).astype(int)


def latest_sales(rows):
    """Return the achieved units of each product and salesperson in the last month of the rows."""
    period = period_of(rows)
    last = rows[period == period.max()]
    return last.groupby(CODES)[TARGET].sum().astype(float).to_dict()


def fit(rows):
    mappings = {key: sorted(rows[key].unique().tolist()) for key in CODES}
    model = RandomForestRegressor(
        n_estimators=32, min_samples_leaf=4, max_depth=16, random_state=42
    )
    model.fit(encode(rows, mappings), rows[TARGET].to_numpy())
    return {
        "version": 2,
        "model": model,
        "features": FEATURES,
        "latest_month": int(period_of(rows).max()),
        "latest_sales": latest_sales(rows),
        **mappings,
    }


def evaluate_month(rows, month):
    """Train on earlier months, then compare the forest with two simple rules on this month."""
    period = period_of(rows)
    training = rows[period < month]
    held_out = rows[period == month]
    bundle = fit(training)

    known = held_out[CODES].isin({key: bundle[key] for key in CODES}).all(axis=1)
    batch = held_out[known]
    if batch.empty:
        raise ValueError("No held-out rows have both a known product and salesperson")
    actual = batch[TARGET].to_numpy()
    target = batch["TARGET_IN_EA"].to_numpy()
    previous = np.array([
        bundle["latest_sales"].get(pair, np.nan) for pair in batch[CODES].itertuples(index=False, name=None)
    ])
    predicted = bundle["model"].predict(encode(batch, bundle))
    return {
        "holdout": f"{month // 100:04d}-{month % 100:02d}",
        "train_rows": len(training),
        "scored_rows": len(batch),
        "unknown_rows": len(held_out) - len(batch),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "target_mae": float(mean_absolute_error(actual, target)),
        # A pair without sales in the previous month falls back to its target.
        "previous_month_mae": float(
            mean_absolute_error(actual, np.where(np.isnan(previous), target, previous))
        ),
    }


def evaluate(rows):
    """Return the latest month's scores, plus every month that has an earlier month to learn from."""
    months = sorted(period_of(rows).unique().tolist())
    if len(months) < 2:
        raise ValueError("At least two distinct months are required")
    scores = [evaluate_month(rows, month) for month in months[1:-1] if can_score(rows, month)]
    scores.append(evaluate_month(rows, months[-1]))
    return {**scores[-1], "months": scores}


def can_score(rows, month):
    """An earlier month without any known pair is skipped. The latest month must be scored."""
    period = period_of(rows)
    seen = {key: rows.loc[period < month, key].unique() for key in CODES}
    return bool(rows.loc[period == month, CODES].isin(seen).all(axis=1).any())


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
