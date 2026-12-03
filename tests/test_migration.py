"""Migration for /run (app/migration.py, GPRadar 09c): the migrate form field."""

import base64
import json

import cv2
import numpy as np
import pytest

from app import migration, pipeline
from app.pipeline import ProcessingOptions, migrate_step, prepare
from tests.test_api import RunResponse
from tests.test_fit import hyperbola_box_px
from tests.test_pipeline import DT, SPACING, scan_input, synthetic_bscan

GPRMAX_SAMPLE = "gprmax_field_400mhz_seed182"
IMAGE_SAMPLE = "mendeley_utility_0028"


def run(client, **data):
    response = client.post("/run", data=data)
    assert response.status_code == 200, response.text
    return RunResponse.model_validate(response.json())


def png_shape(text):
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), np.uint8), cv2.IMREAD_GRAYSCALE).shape


def test_vendored_block_points_02b_at_the_api_copy():
    import sys

    from app.gpr import preprocessing

    module = sys.modules["02b_preprocessing"]
    assert module is preprocessing or module.__file__.endswith("02b_preprocessing.py")
    assert hasattr(module, "run_chain")


def test_point_diffractor_focuses_at_its_true_top():
    # synthetic_bscan: diffractor under trace 32 (1.6 m), apex 25 ns after the
    # pulse at 0.1 m/ns: top 1.25 m. The chain's time zero is the direct wave's
    # first break, 1.8 ns before the pulse peak; the focus depth is measured
    # from the transmission time instead, as the circle's is.
    prepared = prepare(scan_input(synthetic_bscan()), "full", {}, max_elements=10**7)
    assert prepared.time_shift_samples * DT * 1e9 == pytest.approx(1.2)  # the onset, not the 3 ns peak
    box = hyperbola_box_px(int(round(prepared.time_shift_samples)))
    png, foci, notes = migrate_step(prepared, ProcessingOptions(), "full", 10**7, [box], [{}])
    assert png is not None and notes == [migration.WARN_MIGRATION]
    (focus,) = foci
    assert focus["x_m"] == pytest.approx(32 * SPACING, abs=SPACING)
    assert focus["depth_m"] == pytest.approx(0.1 * 25 / 2, abs=0.01)


def test_focus_depth_without_a_time_reference_is_the_onset_depth():
    # Through migrate_for_run directly: reference 0 gives focus_points' own depth.
    prepared = prepare(scan_input(synthetic_bscan()), "full", {}, max_elements=10**7)
    box = hyperbola_box_px(int(round(prepared.time_shift_samples)))
    args = (
        np.asarray(prepared.record, dtype=np.float64), "raw", DT * 1e9, SPACING, 0.1, 400.0,
        prepared.steps_run, prepared.gain_method, prepared.gain_options, [box], prepared.model_image.shape,
    )
    (onset,) = migration.migrate_for_run(*args)[1]
    (moved,) = migration.migrate_for_run(*args, time_reference_ns=1.8)[1]
    assert onset["depth_m"] - moved["depth_m"] == pytest.approx(0.1 * 1.8 / 2, abs=1e-4)


def test_boxes_without_a_circle_get_no_focus():
    prepared = prepare(scan_input(synthetic_bscan()), "full", {}, max_elements=10**7)
    box = hyperbola_box_px(int(round(prepared.time_shift_samples)))
    _png, foci, _notes = migrate_step(prepared, ProcessingOptions(), "full", 10**7, [box, box], [None, {}])
    assert foci[0] is None and foci[1] is not None


def test_record_over_the_migration_limit_is_skipped_with_a_warning():
    prepared = prepare(scan_input(synthetic_bscan()), "full", {}, max_elements=10**7)
    png, foci, notes = migrate_step(prepared, ProcessingOptions(migrate=True), "full", 100, [], [])
    n_values = prepared.record.size
    assert png is None
    assert notes == [f"migration skipped: record too large for migration ({n_values} values, limit 100)"]


def test_migrate_max_elements_default_and_environment(monkeypatch):
    from app.config import Settings, load_settings

    assert Settings().migrate_max_elements == 500_000
    monkeypatch.setenv("MIGRATE_MAX_ELEMENTS", "123456")
    assert load_settings().migrate_max_elements == 123_456


def test_gprmax_sample_over_the_migration_limit_keeps_detections_and_circles(make_client):
    # The gprMax sample has 3197 x 101 = 322897 values: under the default limit.
    with make_client(migrate_max_elements=300_000) as small:
        skipped = small.post("/run", data={"sample_id": GPRMAX_SAMPLE}).json()
        off = small.post("/run", data={"sample_id": GPRMAX_SAMPLE, "migrate": "false"}).json()
    assert skipped["images"]["migrated_png"] is None
    assert "migration skipped: record too large for migration (322897 values, limit 300000)" in skipped["warnings"]
    assert migration.WARN_MIGRATION not in skipped["warnings"]
    assert skipped["detections"] == off["detections"]
    assert all(d["circle"] is None or d["circle"]["migrated_focus"] is None for d in skipped["detections"])
    assert skipped["timings_ms"]["migrate"] < 50


# --- over the API -------------------------------------------------------------------


def test_gprmax_sample_is_migrated_by_default(client):
    body = run(client, sample_id=GPRMAX_SAMPLE)
    assert body.images.migrated_png
    assert png_shape(body.images.migrated_png) == png_shape(body.images.processed_png)  # same display rule
    assert migration.WARN_MIGRATION in body.warnings
    assert body.timings_ms.migrate > 0
    for detection in body.detections:
        if detection.circle is not None:
            assert "migrated_focus" in detection.circle.model_fields_set


def test_migration_never_changes_the_detections(client):
    on = client.post("/run", data={"sample_id": GPRMAX_SAMPLE, "migrate": "true"}).json()
    off = client.post("/run", data={"sample_id": GPRMAX_SAMPLE, "migrate": "false"}).json()
    assert on["images"]["migrated_png"] and off["images"]["migrated_png"] is None
    for detection in on["detections"] + off["detections"]:
        if detection["circle"] is not None:
            focus = detection["circle"].pop("migrated_focus")
            assert focus is None or detection in on["detections"]
    assert on["detections"] == off["detections"]
    assert on["images"]["processed_png"] == off["images"]["processed_png"]
    assert migration.WARN_MIGRATION not in off["warnings"] and off["timings_ms"]["migrate"] == 0


def test_migration_follows_the_steps_and_gain(client):
    sec = run(client, sample_id=GPRMAX_SAMPLE)  # the default gain since 2.2.0
    no_gain = run(client, sample_id=GPRMAX_SAMPLE, steps=json.dumps(["time_zero", "dewow", "background", "bandpass"]))
    agc = run(client, sample_id=GPRMAX_SAMPLE, gain_method="agc")
    assert len({agc.images.migrated_png, no_gain.images.migrated_png, sec.images.migrated_png}) == 3


def test_gprmax_detection_1_focus_is_near_the_circle_top(client, real_model):
    if not real_model:
        pytest.skip("real best.onnx not available (set MODEL_PATH or put it in model/best.onnx)")
    circle = run(client, sample_id=GPRMAX_SAMPLE).detections[0].circle
    assert circle.status == "ok" and circle.migrated_focus is not None
    assert circle.migrated_focus.x_m == pytest.approx(circle.x_m, abs=0.1)
    # Same transmission time as the circle (it was +0.094 m from the time-zero onset).
    assert circle.migrated_focus.depth_m == pytest.approx(circle.top_depth_m, abs=0.03)


def test_migrate_without_trace_spacing_warns_and_gives_no_image(client):
    body = run(client, sample_id=IMAGE_SAMPLE, migrate="true")
    assert body.images.migrated_png is None
    assert pipeline.WARN_MIGRATION_NEEDS_AXES in body.warnings
    assert migration.WARN_MIGRATION not in body.warnings


def test_no_migration_and_no_warning_by_default_without_trace_spacing(client):
    response = client.post("/run", data={"sample_id": IMAGE_SAMPLE})
    body = response.json()
    assert "migrated_png" in body["images"] and body["images"]["migrated_png"] is None
    assert pipeline.WARN_MIGRATION_NEEDS_AXES not in body["warnings"]


def test_images_in_detector_mode_are_not_migrated(client):
    meta = json.dumps({"trace_spacing_m": 0.05})  # the sample's manifest gives the time window
    body = run(client, sample_id=IMAGE_SAMPLE, metadata=meta)
    assert body.images.migrated_png is None
    assert pipeline.WARN_MIGRATION_IMAGE_DETECTOR in body.warnings


def test_image_in_full_mode_is_migrated(client):
    meta = json.dumps({"trace_spacing_m": 0.05})
    body = run(client, sample_id=IMAGE_SAMPLE, mode="full", metadata=meta)
    assert body.images.migrated_png
    assert png_shape(body.images.migrated_png) == png_shape(body.images.processed_png)
