"""Circles (app/fit.py): the vendored 09a code and the /run step around it.

tests/fixtures/circle_fixture.json holds the inputs and outputs of GPRadar's
own src/09a_hyperbola_fit.py on an analytic record (one circle under a
common-offset antenna pair, Ricker pulses, no noise). It was made with this
snippet, run from this repo's root with GPRadar's src/ at the vendored tag
(v2.0.0) next to it. GPRadar's 02b is imported before app.fit, so 09a uses
GPRadar's own copy, not the alias app.fit sets up:

    import importlib, json, sys
    from pathlib import Path
    sys.path.insert(0, "../GPRadar/src")
    gpradar_09a = importlib.import_module("09a_hyperbola_fit")
    importlib.import_module("02b_preprocessing")
    from tests.test_fit import CASE, analytic_record, fixture_outputs
    data = analytic_record(CASE)
    out = {"case": CASE, **fixture_outputs(gpradar_09a, data)}
    Path("tests/fixtures/circle_fixture.json").write_text(json.dumps(out, indent=1) + "\n")
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from app import fit
from app.pipeline import prepare
from tests.test_api import RunResponse
from tests.test_pipeline import DT, N_SAMPLES, N_TRACES, SPACING, scan_input, synthetic_bscan

FIXTURE = Path(__file__).parent / "fixtures" / "circle_fixture.json"

# The analytic record. Times in ns, distances in m, frequency in MHz.
CASE = {
    "n_samples": 400,
    "n_traces": 61,
    "dt_ns": 0.05,
    "trace_spacing_m": 0.02,
    "frequency_mhz": 800.0,
    "eps_r": 6.25,
    "offset_m": 0.06,
    "x0_m": 0.6,
    "top_depth_m": 0.25,
    "radius_m": 0.05,
    "transmit_ns": 2.0,  # record time of transmission
    "direct_amplitude": 1.0,
    "target_amplitude": 0.4,
    # A detector-like box over the hyperbola, and one over two quiet traces
    # (too few picks: NaN values).
    "boxes": [[15.0, 108.0, 46.0, 185.0], [50.0, 300.0, 52.0, 320.0]],
}


def ricker(t_ns, frequency_mhz):
    a = (np.pi * frequency_mhz * 1e-3 * t_ns) ** 2
    return (1 - 2 * a) * np.exp(-a)


def analytic_record(case):
    """(samples, traces): direct air wave + the circle's reflection, from 09a's travel-time model."""

    t = np.arange(case["n_samples"])[:, np.newaxis] * case["dt_ns"]
    x = np.arange(case["n_traces"])[np.newaxis, :] * case["trace_spacing_m"]
    velocity = 0.299792458 / math.sqrt(case["eps_r"])
    half = 0.5 * case["offset_m"]
    centre = case["top_depth_m"] + case["radius_m"]
    legs = np.hypot(x - case["x0_m"] - half, centre) + np.hypot(x - case["x0_m"] + half, centre)
    target_ns = case["transmit_ns"] + (legs - 2 * case["radius_m"]) / velocity
    direct_ns = case["transmit_ns"] + case["offset_m"] / 0.299792458
    f = case["frequency_mhz"]
    data = case["direct_amplitude"] * ricker(t - direct_ns, f) + case["target_amplitude"] * ricker(t - target_ns, f)
    return np.ascontiguousarray(data)


def _plain(value):
    """JSON-safe copy: tuples -> lists, NaN -> None, NumPy scalars -> Python."""

    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(value) else float(value)
    return value


def fixture_outputs(module, data):
    """What the fixture stores, computed with ``module`` (GPRadar's 09a, or app.fit)."""

    return _plain(
        {
            "data_sum": float(data.sum()),
            "data_abs_sum": float(np.abs(data).sum()),
            "time_reference_ns": module.time_reference_ns(data, CASE["dt_ns"], CASE["offset_m"], "raw"),
            "rows": module.circles_from_detections(
                data,
                CASE["dt_ns"],
                CASE["trace_spacing_m"],
                CASE["boxes"],
                CASE["eps_r"],
                CASE["offset_m"],
                "raw",
                CASE["frequency_mhz"],
            ),
        }
    )


def assert_same(actual, expected, path="out"):
    if expected is None:
        assert actual is None, path
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12), path
    elif isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            assert_same(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{index}]")
    else:
        assert actual == expected, path


def test_vendored_09a_reproduces_the_gpradar_fixture():
    stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert stored["case"] == CASE
    actual = fixture_outputs(fit, analytic_record(CASE))
    assert_same(actual, {key: stored[key] for key in actual})
    # The fixture is meaningful: the real box finds the circle, the quiet one does not.
    good, quiet = stored["rows"]
    assert good["status"] == "ok"
    assert good["x0_m"] == pytest.approx(CASE["x0_m"], abs=0.005)
    assert good["top_depth_m"] == pytest.approx(CASE["top_depth_m"], abs=0.005)
    assert quiet["status"] == "too_few_picks" and quiet["x0_m"] is None
    assert good["reason"] is None and quiet["reason"] == "fewer than 5 picks"


def test_02b_alias_points_at_the_vendored_preprocessing():
    import sys

    from app.gpr import preprocessing

    module = sys.modules["02b_preprocessing"]
    assert module is preprocessing or Path(module.__file__).name == "02b_preprocessing.py"


# --- the /run step -------------------------------------------------------------


def hyperbola_box_px(shift_samples=0):
    """Model-image box (224 x 224) over synthetic_bscan's hyperbola, in record time minus shift."""

    # Apex at 3 + 25 ns, flanks at +/- 0.5 m about 1.9 ns later; dt 0.1 ns.
    top, bottom = (280 - 10 - shift_samples), (300 + 15 - shift_samples)
    first, last = 22, 43
    return [first * 224 / N_TRACES, top * 224 / N_SAMPLES, (last + 1) * 224 / N_TRACES, bottom * 224 / N_SAMPLES]


def test_full_mode_fits_the_processed_record_with_the_time_zero_shift():
    prepared = prepare(scan_input(synthetic_bscan()), "full", {}, max_elements=10**7)
    assert prepared.fit_data.shape == (N_SAMPLES, N_TRACES) and prepared.fit_data.dtype == np.float64
    assert prepared.fit_raw is not None and prepared.dt_ns == pytest.approx(DT * 1e9)
    assert prepared.time_shift_samples > 0  # the chain moved the record up
    box = hyperbola_box_px(int(round(prepared.time_shift_samples)))
    (circle,), notes = fit.circles_for_boxes(prepared, [box], [0.9])
    assert notes == []
    # Point diffractor at trace 32 (1.6 m), apex 25 ns after transmission at 0.1 m/ns.
    assert circle["x_m"] == pytest.approx(32 * SPACING, abs=0.01)
    assert circle["top_depth_m"] == pytest.approx(0.1 * 25 / 2, abs=0.03)
    assert circle["n_picks"] >= 5 and circle["velocity_m_ns"] == 0.1


def test_detector_mode_fits_the_unprocessed_record_and_warns():
    prepared = prepare(scan_input(synthetic_bscan()), "detector", {}, max_elements=10**7)
    assert prepared.time_shift_samples == 0.0 and prepared.fit_raw is None
    (circle,), notes = fit.circles_for_boxes(prepared, [hyperbola_box_px()], [0.9])
    assert notes == [fit.WARN_UNPROCESSED]
    assert circle["x_m"] == pytest.approx(32 * SPACING, abs=0.01)


def test_fit_cap_keeps_the_most_confident():
    assert fit.MAX_FITS == 30
    prepared = prepare(scan_input(synthetic_bscan()), "detector", {}, max_elements=10**7)
    boxes = [hyperbola_box_px()] * 5
    scores = [0.2, 0.9, 0.1, 0.8, 0.5]
    circles, notes = fit.circles_for_boxes(prepared, boxes, scores, max_fits=3)
    assert [c is not None for c in circles] == [False, True, False, True, True]
    assert "circles fitted for the 3 most confident detections only; 2 skipped" in notes


def test_run_attaches_circles_and_times_the_fit(client):
    response = client.post("/run", data={"sample_id": "gprmax_field_400mhz_seed182"})
    assert response.status_code == 200, response.text
    body = RunResponse.model_validate(response.json())
    assert body.timings_ms.fit >= 0
    assert body.detections and all(d.circle is not None for d in body.detections)
    assert fit.WARN_NEEDS_AXES not in body.warnings


def test_circle_is_null_without_trace_spacing(client):
    # A plain image has no trace spacing or time window unless the user sends them.
    response = client.post("/run", data={"sample_id": "mendeley_utility_0028"})
    body = RunResponse.model_validate(response.json())
    assert body.detections and all(d.circle is None for d in body.detections)
    assert body.warnings.count(fit.WARN_NEEDS_AXES) == 1
    assert body.timings_ms.fit >= 0


def test_circle_is_null_with_spacing_but_no_time_window(client):
    # Uploaded, not by sample_id: the sample's manifest gives it a time window.
    image = (Path(__file__).resolve().parents[1] / "app" / "samples" / "mendeley_utility_0028.jpg").read_bytes()
    meta = json.dumps({"trace_spacing_m": 0.05})
    response = client.post("/run", files={"file": ("scan.jpg", image, "image/jpeg")}, data={"metadata": meta})
    body = RunResponse.model_validate(response.json())
    assert body.detections and all(d.circle is None for d in body.detections)
    assert fit.WARN_NEEDS_AXES in body.warnings


def test_image_circles_warn_about_the_time_reference(client):
    meta = json.dumps({"trace_spacing_m": 0.05, "time_window_ns": 50})
    body = RunResponse.model_validate(
        client.post("/run", data={"sample_id": "mendeley_utility_0028", "metadata": meta}).json()
    )
    assert body.detections and all(d.circle is not None for d in body.detections)
    assert fit.WARN_IMAGE in body.warnings
    assert fit.WARN_NEEDS_AXES not in body.warnings


def test_detector_mode_on_a_raw_record_warns_over_the_api(client):
    body = RunResponse.model_validate(
        client.post("/run", data={"sample_id": "gprmax_field_400mhz_seed182", "mode": "detector"}).json()
    )
    assert fit.WARN_UNPROCESSED in body.warnings


def test_circle_payload_turns_nan_into_null_and_rounds():
    row = {
        "x0_m": 1.234567,
        "top_depth_m": float("nan"),
        "centre_depth_m": 0.5,
        "radius_m": 0.1,
        "x0_std_m": 0.001,
        "centre_depth_std_m": float("nan"),
        "radius_std_m": 0.2,
        "rms_ns": 0.123456,
        "n_picks": 7,
        "velocity_m_ns": 0.1,
        "fitted_velocity_m_ns": float("nan"),
        "status": "radius_unresolved",
        "reason": "radius larger than the box",
    }
    circle = fit.circle_payload(row)
    assert circle["x_m"] == 1.2346 and circle["rms_ns"] == 0.1235
    assert circle["reason"] == "radius larger than the box"
    assert circle["top_depth_m"] is None and circle["fitted_velocity_m_ns"] is None
    assert circle["status"] in fit.STATUSES


# --- the gprMax sample: plausibility checks (09a v2.0.0) ----------------------

GPRMAX_SAMPLE = "gprmax_field_400mhz_seed182"
# The visible target, from the sample's scene: x from the first trace, top depth.
TRUTH_X_M, TRUTH_TOP_M = 2.5249, 0.9784


def test_no_metres_wide_circle_is_ok_on_the_gprmax_sample(client):
    body = RunResponse.model_validate(client.post("/run", data={"sample_id": GPRMAX_SAMPLE}).json())
    circles = [d.circle for d in body.detections if d.circle is not None]
    assert circles
    for circle in circles:
        assert (circle.status == "ok") == (circle.reason is None)
        if circle.radius_m is not None and circle.radius_m > 2.0:
            assert circle.status != "ok", circle


def test_gprmax_sample_detection_1_finds_the_target(client, real_model):
    if not real_model:
        pytest.skip("real best.onnx not available (set MODEL_PATH or put it in model/best.onnx)")
    # AGC, the chain these truths were checked with (the default is SEC since 2.2.0).
    data = {"sample_id": GPRMAX_SAMPLE, "gain_method": "agc"}
    body = RunResponse.model_validate(client.post("/run", data=data).json())
    circle = body.detections[0].circle
    assert body.detections[0].id == 1 and circle.status == "ok"
    assert circle.x_m == pytest.approx(TRUTH_X_M, abs=0.002)
    assert circle.top_depth_m == pytest.approx(TRUTH_TOP_M, abs=0.002)
