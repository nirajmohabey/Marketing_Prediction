from unittest.mock import Mock

import pytest

from server import app


VALID = dict(PROD_CD="product", SLSMAN_CD="rep", PLAN_MONTH="10", TARGET_IN_EA="25.5")


@pytest.fixture
def client(monkeypatch):
    app._recent.clear()
    monkeypatch.setattr(app.util, "get_PROD_CD", lambda: ["product"])
    monkeypatch.setattr(app.util, "get_SLSMAN_CD", lambda: ["other", "rep"])
    monkeypatch.setattr(app.util, "get_latest_sale", lambda *pair: ("December 2019", 1234.0))
    model = Mock()
    model.predict.return_value = [12.34567]
    monkeypatch.setattr(app, "load_model", lambda: model)
    return app.app.test_client()


def test_valid_form(client):
    assert not app.app.debug
    assert client.get("/predict").status_code == 200
    result = client.post("/predict", data=VALID)
    assert result.status_code == 200 and b"12.346" in result.data
    assert b"December 2019: 1,234 units" in result.data
    app.load_model().predict.assert_called_once_with([[0, 1, 10, 25.5]])


def test_new_pair_has_no_last_month(client, monkeypatch):
    monkeypatch.setattr(app.util, "get_latest_sale", lambda *pair: None)
    assert b"No sales recorded last month" in client.post("/predict", data=VALID).data


@pytest.mark.parametrize("key,value", [
    ("PROD_CD", "unknown"), ("SLSMAN_CD", "unknown"), ("PLAN_MONTH", "13"),
    ("PLAN_MONTH", ""), ("TARGET_IN_EA", "nan"), ("TARGET_IN_EA", "inf"),
    ("TARGET_IN_EA", "-1"), ("TARGET_IN_EA", "2" * 21),
    ("TARGET_IN_EA", ["1", "2"]),
])
def test_input_rejected_before_predict(client, key, value):
    response = client.post("/predict", data={**VALID, key: value})
    assert response.status_code == 400
    assert response.json == {"error": "Invalid prediction fields"}
    app.load_model().predict.assert_not_called()


def test_request_limits(client):
    assert client.post("/predict", data=VALID, content_type="multipart/form-data").status_code == 415
    assert client.post("/predict", data={"x": "a" * 4096}).status_code == 413
    with app._slots, app._slots:
        assert client.post("/predict", data=VALID).status_code == 429
    for _ in range(57):
        assert client.post("/predict", json={}).status_code == 415
    assert client.post("/predict", data=VALID).status_code == 429
    app.load_model().predict.assert_not_called()
