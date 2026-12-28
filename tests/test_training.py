import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.highway_to_hell import FEATURES, encode, train


@pytest.fixture
def rows():
    return pd.DataFrame(
        [
            ["PROD_2", "SLSMAN_2", 12, 100, 2020, 120],
            ["PROD_10", "SLSMAN_10", 12, 200, 2020, 120],
            ["PROD_2", "SLSMAN_2", 1, 150, 2021, 160],
            ["PROD_1", "SLSMAN_1", 1, 500, 2021, 800],
        ],
        columns=[*FEATURES, "PLAN_YEAR", "ACH_IN_EA"],
    )


def test_latest_month_and_export_use_their_own_training_codes(tmp_path, rows):
    workbook = tmp_path / "input.xlsx"
    output = tmp_path / "artifacts" / "Sales_model.pkl"
    rows.to_excel(workbook, index=False)
    metrics = train(workbook, output)
    assert metrics["holdout"] == "2021-01"
    assert metrics["train_rows"] == 2
    assert metrics["scored_rows"] == metrics["unknown_rows"] == 1
    assert metrics["mae"] == metrics["rmse"] == 40
    assert metrics["target_mae"] == 10
    bundle = pickle.loads(output.read_bytes())
    assert bundle["version"] == 1
    assert bundle["features"] == FEATURES
    assert bundle["PROD_CD"] == ["PROD_1", "PROD_10", "PROD_2"]
    assert bundle["SLSMAN_CD"] == ["SLSMAN_1", "SLSMAN_10", "SLSMAN_2"]
    batch = encode(rows, bundle)
    np.testing.assert_array_equal(batch[0], [2, 2, 12, 100])
    np.testing.assert_array_equal(batch[-1], [0, 0, 1, 500])
    assert np.isfinite(bundle["model"].predict(batch)).all()
    with pytest.raises(ValueError):
        encode(rows.assign(PROD_CD="new"), bundle)


@pytest.mark.parametrize(
    "field,value",
    [("PROD_CD", " "), ("PLAN_MONTH", 13), ("ACH_IN_EA", -1), ("TARGET_IN_EA", np.inf)],
)
def test_invalid_workbook_does_not_replace_artifact(tmp_path, rows, field, value):
    workbook, output = tmp_path / "bad.xlsx", tmp_path / "model.pkl"
    rows.assign(**{field: value}).to_excel(workbook, index=False)
    output.write_bytes(b"existing")
    with pytest.raises(ValueError, match=field):
        train(workbook, output)
    assert output.read_bytes() == b"existing"


def test_notebook_uses_cli_implementation():
    notebook = Path(__file__).resolve().parents[1] / "model/HIGHWAY_TO_HELL.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    compile(code, str(notebook), "exec")
    assert "from model.highway_to_hell import" in code and "train(" in code
    assert "fit_transform" not in code and "google.colab" not in code


def test_requires_a_scorable_future_month(tmp_path, rows):
    workbook, output = tmp_path / "rows.xlsx", tmp_path / "model.pkl"
    for data, message in (
        (rows.iloc[:2], "two distinct months"),
        (rows.drop(index=2), "No held-out rows"),
        (rows.drop(columns="PLAN_YEAR"), "PLAN_YEAR"),
    ):
        data.to_excel(workbook, index=False)
        with pytest.raises(ValueError, match=message):
            train(workbook, output)
    assert not output.exists()
