"""The served interval must be the one the backtest measures.

The bug this guards: the API labelled every point "90%" while the interval it
served for the champion models was a hardcoded +/-1.5 C band. The conformal
half-widths in models/backtest.json are the only intervals whose coverage is
measured, so they are what gets served, and the label follows the interval.
"""

import json
import math
from pathlib import Path

import pytest

from src.api.routes.forecast import _confidence_label
from src.models.loader import BACKTEST_PATH, ModelManager, load_conformal_halfwidths


def _artifact():
    return json.loads(Path(BACKTEST_PATH).read_text())


def test_backtest_artifact_carries_conformal_widths():
    widths = load_conformal_halfwidths()
    assert widths, "backtest.json has no conformal_90 block to serve from"
    for model, horizons in widths.items():
        for horizon, width in horizons.items():
            assert horizon in (1, 2, 3), (model, horizon)
            assert math.isfinite(width) and width > 0, (model, horizon, width)


def test_lgbm_interval_is_its_measured_width():
    widths = load_conformal_halfwidths()
    expected = widths["lgbm"][1]
    manager = ModelManager()
    manager.conformal_halfwidths = widths
    lower, upper, method, coverage = manager.conformal_interval("lgbm", 1, 20.0)
    assert method == "conformal"
    assert coverage == 0.9
    assert upper - 20.0 == pytest.approx(expected, abs=1e-9)
    assert 20.0 - lower == pytest.approx(expected, abs=1e-9)


def test_unknown_model_falls_back_to_widest_measured_width():
    widths = load_conformal_halfwidths()
    widest = max(w[1] for w in widths.values() if 1 in w)
    manager = ModelManager()
    manager.conformal_halfwidths = widths
    lower, upper, method, coverage = manager.conformal_interval("ensemble", 1, 20.0)
    assert method == "conformal_conservative"
    assert coverage == 0.9
    assert upper - 20.0 == pytest.approx(widest, abs=1e-9)


def test_no_artifact_means_no_claim():
    manager = ModelManager()
    manager.conformal_halfwidths = {}
    assert manager.conformal_interval("lgbm", 1, 20.0) is None


def test_infinite_width_is_dropped_not_served(tmp_path):
    payload = {"conformal_90": {"lgbm": {"day1": {"halfwidth_c": float("inf")},
                                         "day2": {"halfwidth_c": 2.0}}}}
    path = tmp_path / "backtest.json"
    path.write_text(json.dumps(payload))
    widths = load_conformal_halfwidths(path)
    assert widths == {"lgbm": {2: 2.0}}


@pytest.mark.parametrize("coverage,label", [(None, "uncalibrated"), (0.9, "90%"), (0.8, "80%")])
def test_label_follows_the_interval(coverage, label):
    assert _confidence_label(coverage) == label


def test_measured_coverage_holds_on_folds_calibration_never_saw():
    """The gate the parent asked for: the served widths must actually cover.

    ``pooled_coverage`` in the artifact is computed by walk_forward_coverage on
    folds after the calibration data, so this is a check on held-out behaviour,
    not on the calibration set itself.
    """
    artifact = _artifact()
    checked = 0
    for model, horizons in artifact.get("conformal_90", {}).items():
        for day, entry in horizons.items():
            target = entry.get("target_coverage")
            pooled = entry.get("pooled_coverage")
            if target is None or pooled is None:
                continue
            assert pooled >= target - 0.05, f"{model} {day}: coverage {pooled:.3f} < {target}"
            checked += 1
    assert checked >= 9, f"expected widths for at least 3 models x 3 horizons, checked {checked}"


def test_api_points_name_their_interval():
    from fastapi.testclient import TestClient
    from src.api.main import app, load_config

    app.state.config = load_config()
    if not hasattr(app.state, "model_manager"):
        manager = ModelManager()
        try:
            manager.load_models(load_config())
        except Exception:
            pass
        app.state.model_manager = manager

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/forecast")
    assert response.status_code == 200
    for point in response.json()["forecasts"]:
        method = point.get("interval_method")
        assert method in {"conformal", "conformal_conservative", "model", "uncalibrated", "placeholder"}
        if point.get("interval_coverage") == 0.9:
            assert point["confidence"] == "90%"
        else:
            assert point["confidence"] == "uncalibrated"
