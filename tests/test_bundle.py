import pickle
from unittest.mock import Mock

import pytest
from server import app, util


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(util, "ARTIFACTS", tmp_path)
    util.load_bundle.cache_clear()
    app._recent.clear()
    yield tmp_path / "Sales_model.pkl"
    util.load_bundle.cache_clear()


def test_unavailable_or_legacy_artifact_returns_503(artifact):
    client = app.app.test_client()
    assert client.get("/").status_code == 503
    for invalid in [[], {"version": 0}, {"version": 1}, {"version": 2, "features": util.FEATURES}]:
        artifact.write_bytes(pickle.dumps(invalid))
        assert client.get("/product_code").status_code == 503
    artifact.write_bytes(b"truncated file")
    assert client.get("/").status_code == 503


def test_invalid_model_response_is_not_an_achievement(monkeypatch):
    app._recent.clear()
    model = Mock()
    model.predict.return_value = [float("nan")]
    monkeypatch.setattr(app, "load_model", lambda: model)
    monkeypatch.setattr(util, "get_PROD_CD", lambda: ("A",))
    monkeypatch.setattr(util, "get_SLSMAN_CD", lambda: ("B",))
    assert app.app.test_client().post("/predict", data={
        "PROD_CD": "A", "SLSMAN_CD": "B", "PLAN_MONTH": 1, "TARGET_IN_EA": 23,
    }).status_code == 503

def test_full_workbook_matches_every_code_and_real_prediction(artifact):
    from model.highway_to_hell import read_sales, fit, encode, WORKBOOK
    from werkzeug.datastructures import MultiDict

    rows = read_sales(WORKBOOK)
    bundle = fit(rows)
    artifact.write_bytes(pickle.dumps(bundle))
    client = app.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/product_code").json["PROD_CD"] == sorted(rows.PROD_CD.unique())
    assert client.get("/salesman_code").json["SLSMAN_CD"] == sorted(rows.SLSMAN_CD.unique())
    assert (len(bundle["PROD_CD"]), len(bundle["SLSMAN_CD"])) == (86, 224)
    samples = rows.drop_duplicates("PROD_CD")
    import pandas as pd
    samples = pd.concat([samples, rows.drop_duplicates("SLSMAN_CD")])
    matrix = encode(samples, bundle)
    for fields, expected in zip(samples[bundle["features"]].to_dict("records"), matrix):
        form = MultiDict({k: str(v) for k, v in fields.items()})
        assert app.parse_features(form) == expected.tolist()
    result = client.post("/predict", data=form)
    assert result.status_code == 200
    expected = float(bundle["model"].predict(matrix[-1:])[0])
    assert f"Achievement {round(expected, 3)}".encode() in result.data
    december = rows[rows.PLAN_MONTH == 12].iloc[0]
    month, units = util.get_latest_sale(december.PROD_CD, december.SLSMAN_CD)
    assert (month, units) == ("December 2019", december.ACH_IN_EA)
    assert util.get_latest_sale("PROD_3", "nobody") is None
