"""Processing steps and gain for /run: the steps, gain_method and sec_* form fields."""

import base64
import json

import numpy as np
import pytest

from app import pipeline
from app.gpr import preprocessing
from app.gpr.chain import process_scene_array
from app.readers import read_path, read_scan_npz
from app.config import SAMPLES_DIR, Settings
from tests.test_api import RunResponse, assert_error

GPRMAX_SAMPLE = "gprmax_field_400mhz_seed182"
IMAGE_SAMPLE = "mendeley_utility_0028"
ALL_STEPS = ["time_zero", "dewow", "background", "bandpass", "gain"]
# The SEC warning of 2.0 and 2.1; gone since 2.2.0, when SEC became the default.
OLD_SEC_WARNING = "The detector was trained on AGC-style images; SEC was validated on few scenes."


def run(client, **data):
    response = client.post("/run", data=data)
    assert response.status_code == 200, response.text
    return RunResponse.model_validate(response.json())


def detections(body):
    return [d.model_dump() for d in body.detections]


# --- the default chain is unchanged ------------------------------------------------


def test_run_chain_with_every_step_is_the_05a_chain_bit_for_bit():
    scan = read_scan_npz(SAMPLES_DIR / f"{GPRMAX_SAMPLE}.npz", Settings()).scan
    data = np.asarray(scan.data, dtype=np.float64)
    expected, picks, _windows = process_scene_array(data, scan.dt, scan.frequency)
    processed, info = preprocessing.run_chain(data, scan.dt, scan.frequency)
    assert np.array_equal(processed, expected)
    assert np.array_equal(info["time_zero_picks"], picks)


def test_agc_with_steps_missing_gives_the_golden_images_and_detections(client):
    # The image golden.json was made from: the 05a chain (AGC), robust 8 bit, 224 x 224.
    scan = read_scan_npz(SAMPLES_DIR / f"{GPRMAX_SAMPLE}.npz", Settings()).scan
    grey, _windows = pipeline.chain_to_uint8(scan.data, scan.dt, scan.frequency)
    expected_png = pipeline.png_base64(pipeline.resize_to_model(grey))

    default = run(client, sample_id=GPRMAX_SAMPLE, gain_method="agc")
    every = run(client, sample_id=GPRMAX_SAMPLE, gain_method="agc", steps=json.dumps(list(reversed(ALL_STEPS))))
    assert default.images.processed_png == expected_png
    assert every.images.processed_png == expected_png
    assert detections(every) == detections(default)
    assert default.processing.steps_run == ALL_STEPS
    assert default.processing.steps_skipped == []
    assert default.processing.steps_available == ALL_STEPS
    parameters = default.processing.parameters
    assert parameters.gain_method == "agc" and parameters.agc_ns == pytest.approx(7.5)
    assert parameters.dewow_ns == pytest.approx(7.5)
    assert (parameters.band_low_hz, parameters.band_high_hz) == (2e8, 8e8)
    assert parameters.sec_power is None


def test_default_gain_is_sec_on_raw_records(client):
    default = run(client, sample_id=GPRMAX_SAMPLE)
    sec = run(client, sample_id=GPRMAX_SAMPLE, gain_method="sec")
    agc = run(client, sample_id=GPRMAX_SAMPLE, gain_method="agc")
    parameters = default.processing.parameters
    assert parameters.gain_method == "sec" and parameters.agc_ns is None
    assert (parameters.sec_attenuation_db_m, parameters.sec_max_gain_db, parameters.sec_power) == (2.0, 60.0, 1.0)
    assert default.images.processed_png == sec.images.processed_png != agc.images.processed_png
    assert detections(default) == detections(sec)
    assert OLD_SEC_WARNING not in default.warnings and default.warnings == sec.warnings


def test_default_gain_stays_agc_on_images_in_full_mode(client):
    body = run(client, sample_id=IMAGE_SAMPLE, mode="full")
    agc = run(client, sample_id=IMAGE_SAMPLE, mode="full", gain_method="agc")
    assert body.processing.parameters.gain_method == "agc"
    assert body.images.processed_png == agc.images.processed_png


def test_steps_without_gain_change_the_processed_image(client):
    default = run(client, sample_id=GPRMAX_SAMPLE, migrate="false")
    no_gain = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", steps=json.dumps(ALL_STEPS[:-1]))
    assert no_gain.images.processed_png != default.images.processed_png
    assert "gain" not in no_gain.processing.steps_run
    assert {"name": "gain", "reason": "not requested"} in [s.model_dump() for s in no_gain.processing.steps_skipped]
    assert no_gain.processing.parameters.gain_method is None and no_gain.processing.parameters.agc_ns is None


def test_empty_steps_run_nothing(client):
    body = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", steps="[]")
    assert body.processing.steps_run == []
    assert [s.name for s in body.processing.steps_skipped] == ALL_STEPS


# --- gain: AGC or SEC --------------------------------------------------------------


def test_sec_gain_changes_the_image_and_reports_its_settings(client):
    agc = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", gain_method="agc")
    sec = run(
        client, sample_id=GPRMAX_SAMPLE, migrate="false", gain_method="sec",
        sec_attenuation_db_m="3", sec_max_gain_db="50", sec_power="0.5",
    )
    assert sec.images.processed_png != agc.images.processed_png
    parameters = sec.processing.parameters
    assert parameters.gain_method == "sec" and parameters.agc_ns is None
    assert (parameters.sec_attenuation_db_m, parameters.sec_max_gain_db, parameters.sec_power) == (3.0, 50.0, 0.5)
    assert OLD_SEC_WARNING not in sec.warnings and not hasattr(pipeline, "WARN_SEC")


def test_sec_defaults(client):
    parameters = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", gain_method="SEC").processing.parameters
    assert (parameters.sec_attenuation_db_m, parameters.sec_max_gain_db, parameters.sec_power) == (2.0, 60.0, 1.0)


def test_sec_without_gain_in_steps_is_ignored_with_a_warning(client):
    default_no_gain = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", steps=json.dumps(ALL_STEPS[:-1]))
    body = run(
        client, sample_id=GPRMAX_SAMPLE, migrate="false", steps=json.dumps(ALL_STEPS[:-1]),
        gain_method="sec", sec_power="2",
    )
    assert pipeline.WARN_GAIN_NOT_RUN in body.warnings and OLD_SEC_WARNING not in body.warnings
    assert body.processing.parameters.gain_method is None
    assert body.images.processed_png == default_no_gain.images.processed_png


def test_sec_settings_with_agc_are_ignored_with_a_warning(client):
    default = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", gain_method="agc")
    body = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", gain_method="agc", sec_attenuation_db_m="10")
    assert pipeline.WARN_SEC_WITH_AGC in body.warnings
    assert body.processing.parameters.gain_method == "agc"
    assert body.images.processed_png == default.images.processed_png


@pytest.mark.parametrize(
    "field, value",
    [
        ("sec_attenuation_db_m", "-1"),
        ("sec_attenuation_db_m", "101"),
        ("sec_max_gain_db", "121"),
        ("sec_power", "2.5"),
        ("sec_power", "nan"),
        ("sec_power", "lots"),
        ("gain_method", "tpow"),
        ("migrate", "maybe"),
    ],
)
def test_bad_gain_or_migrate_values_are_400(client, field, value):
    data = {"sample_id": GPRMAX_SAMPLE, "gain_method": "sec", field: value}
    assert_error(client.post("/run", data=data), 400, "bad_request")


# --- invalid steps; images; detector mode -------------------------------------------


@pytest.mark.parametrize(
    "steps", ['["dewow", "migrate"]', '"dewow"', '{"dewow": true}', "[1, 2]", "dewow,gain", "[null]"]
)
def test_invalid_steps_are_400(client, steps):
    assert_error(client.post("/run", data={"sample_id": GPRMAX_SAMPLE, "steps": steps}), 400, "bad_request")


def test_image_reports_time_zero_skipped(client):
    body = run(client, sample_id=IMAGE_SAMPLE, mode="full")
    assert body.processing.steps_run == ["dewow", "background", "bandpass", "gain"]
    assert [s.model_dump() for s in body.processing.steps_skipped] == [
        {"name": "time_zero", "reason": "no time zero for images"}
    ]


def test_image_full_mode_with_every_step_is_the_old_image_chain(client):
    grey = read_path(SAMPLES_DIR / f"{IMAGE_SAMPLE}.jpg", Settings())[0].grey
    expected = pipeline.png_base64(pipeline.image_chain_to_uint8(grey, 50e-9 / grey.shape[0], 400e6))
    assert run(client, sample_id=IMAGE_SAMPLE, mode="full").images.processed_png == expected


def test_detector_mode_skips_every_step(client):
    body = run(client, sample_id=IMAGE_SAMPLE)
    assert body.mode == "detector" and body.processing.steps_run == []
    assert [s.model_dump() for s in body.processing.steps_skipped] == [
        {"name": step, "reason": "detector mode"} for step in ALL_STEPS
    ]
    assert pipeline.WARN_STEPS_DETECTOR not in body.warnings


def test_steps_in_detector_mode_are_ignored_with_a_warning(client):
    default = run(client, sample_id=GPRMAX_SAMPLE, mode="detector")
    body = run(client, sample_id=GPRMAX_SAMPLE, mode="detector", steps='["dewow"]', gain_method="sec")
    assert pipeline.WARN_STEPS_DETECTOR in body.warnings
    assert pipeline.WARN_GAIN_DETECTOR in body.warnings
    assert body.images.processed_png == default.images.processed_png
    # Every step sent is the default: nothing to warn about.
    every = run(client, sample_id=GPRMAX_SAMPLE, mode="detector", steps=json.dumps(ALL_STEPS))
    assert pipeline.WARN_STEPS_DETECTOR not in every.warnings


def test_processed_png_is_a_png(client):
    body = run(client, sample_id=GPRMAX_SAMPLE, migrate="false", steps='["bandpass"]')
    assert base64.b64decode(body.images.processed_png)[:8] == b"\x89PNG\r\n\x1a\n"
