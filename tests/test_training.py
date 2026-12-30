import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model.highway_to_hell import FEATURES, encode, evaluate, train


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
    assert metrics["previous_month_mae"] == 40
    assert [month["holdout"] for month in metrics["months"]] == ["2021-01"]
    assert bundle["version"] == 2
    assert bundle["latest_month"] == 202101
    assert bundle["latest_sales"] == {("PROD_2", "SLSMAN_2"): 160, ("PROD_1", "SLSMAN_1"): 800}
    assert bundle["features"] == FEATURES
    assert bundle["PROD_CD"] == ["PROD_1", "PROD_10", "PROD_2"]
    assert bundle["SLSMAN_CD"] == ["SLSMAN_1", "SLSMAN_10", "SLSMAN_2"]
    batch = encode(rows, bundle)
    np.testing.assert_array_equal(batch[0], [2, 2, 12, 100])
    np.testing.assert_array_equal(batch[-1], [0, 0, 1, 500])
    assert np.isfinite(bundle["model"].predict(batch)).all()
    with pytest.raises(ValueError):
        encode(rows.assign(PROD_CD="new"), bundle)


def test_every_later_month_is_compared_with_simple_rules(rows):
    later = rows.iloc[[2, 3]].assign(PLAN_MONTH=2, ACH_IN_EA=[170, 900], TARGET_IN_EA=[100, 1000])
    unseen = rows.iloc[[0]].assign(PLAN_YEAR=2021, PLAN_MONTH=3, PROD_CD="NEW")
    known = later.assign(PLAN_MONTH=4, ACH_IN_EA=[165, 890])
    months = evaluate(pd.concat([rows, later, unseen, known], ignore_index=True))["months"]
    assert [month["holdout"] for month in months] == ["2021-01", "2021-02", "2021-04"]
    february, april = months[1:]
    assert february["previous_month_mae"] == (10 + 100) / 2
    assert february["target_mae"] == (70 + 100) / 2
    # March has no sales for these pairs, so April falls back to the targets.
    assert april["previous_month_mae"] == april["target_mae"]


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
