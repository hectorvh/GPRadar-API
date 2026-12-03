"""Golden test: the API reproduces the research code's detections (needs the real model).

tests/fixtures/golden.json was written by GPRadar src/07a_export_demo_samples.py
with the 06f ONNX path. For every sample the API must give the same number of
boxes at conf >= 0.25, each matching a golden box with IoU >= 0.9.

The golden values were made with AGC. Since 2.2.0 the default gain on raw
records is SEC, so the raw records in "full" mode are requested here with
gain_method=agc; images and "detector" mode are requested as before.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.config import API_VERSION, ROOT


def _load_store_sample_results():
    name = "store_sample_results"
    loaded = sys.modules.get(name)
    if loaded is not None and hasattr(loaded, "values_match"):
        return loaded
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


store_sample_results = _load_store_sample_results()

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "golden.json").read_text(encoding="utf-8"))
MIN_IOU = 0.9


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@pytest.fixture
def golden_client(make_client, real_model):
    if not real_model:
        pytest.skip("real best.onnx not available (set MODEL_PATH or put it in model/best.onnx)")
    with make_client() as client:
        sha = client.get("/health").json()["model"]["sha256"]
        assert sha == GOLDEN["model_sha256"], "golden.json was made with a different best.onnx"
        yield client


# The request field that gives the AGC chain the golden values were made with.
AGC = {"gain_method": "agc"}


def golden_request(sample_id):
    """sample_id, plus gain_method=agc for the samples that run "full" on a raw record."""

    from app.config import SAMPLES_DIR as samples_dir
    from app.readers import load_manifest

    entry = load_manifest(samples_dir)[sample_id]
    raw_full = entry["kind"] != "image" and entry["default_mode"] == "full"
    return {"sample_id": sample_id, **(AGC if raw_full else {})}


@pytest.mark.parametrize("sample", GOLDEN["samples"], ids=[s["id"] for s in GOLDEN["samples"]])
def test_golden_boxes(golden_client, sample):
    response = golden_client.post("/run", data=golden_request(sample["id"]))
    assert response.status_code == 200, response.text
    body = response.json()
    assert [body["input"]["width_px"], body["input"]["height_px"]] == sample["input_size_wh"]
    got = [d for d in body["detections"] if d["confidence"] >= GOLDEN["conf"]]
    assert len(got) == len(sample["boxes"])
    free = list(range(len(got)))
    for want in sample["boxes"]:
        ious = [iou(want["xyxy"], [got[j]["box_px"][k] for k in ("x_min", "y_min", "x_max", "y_max")]) for j in free]
        best = int(np.argmax(ious))
        assert ious[best] >= MIN_IOU
        assert got[free[best]]["confidence"] == pytest.approx(want["score"], abs=0.01)
        free.pop(best)


def test_mendeley_sample_detects_the_known_hyperbola(golden_client):
    """At least one detection >= 0.25 near the hand-labelled box (YOLO label file)."""

    sample_id = "mendeley_utility_0028"
    label = (Path(__file__).resolve().parents[1] / "app" / "samples" / f"{sample_id}.txt").read_text().split()
    cx, cy, w, h = (float(v) for v in label[1:5])
    body = golden_client.post("/run", data={"sample_id": sample_id}).json()
    width, height = body["input"]["width_px"], body["input"]["height_px"]
    truth = [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
    hits = [
        d for d in body["detections"]
        if d["confidence"] >= 0.25
        and iou(truth, [d["box_px"][k] for k in ("x_min", "y_min", "x_max", "y_max")]) >= 0.5
    ]
    assert hits


# --- golden circles: the fit on the three samples -------------------------------------
#
# tests/fixtures/golden_circles.json holds, per sample, each detection's
# confidence and circle (x_m, top_depth_m, radius_m, status), from the default
# request of 2.0 (sample_id only, AGC) with the real best.onnx; the test sends
# golden_request (gain_method=agc for the gprMax sample). Made with this snippet, run
# from the repo root with MODEL_PATH set:
#
#     import hashlib, json, os
#     from pathlib import Path
#     from fastapi.testclient import TestClient
#     from app.config import Settings
#     from app.main import create_app
#     from tests.test_golden import CIRCLE_FIELDS, GOLDEN
#     model = Path(os.environ["MODEL_PATH"])
#     out = {"model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "samples": []}
#     with TestClient(create_app(Settings(model_path=model))) as client:
#         for sample in GOLDEN["samples"]:
#             body = client.post("/run", data={"sample_id": sample["id"]}).json()
#             out["samples"].append({"id": sample["id"], "detections": [
#                 {"id": d["id"], "confidence": d["confidence"],
#                  "circle": d["circle"] and {k: d["circle"][k] for k in CIRCLE_FIELDS}}
#                 for d in body["detections"]]})
#     Path("tests/fixtures/golden_circles.json").write_text(json.dumps(out, indent=1) + "\n")

GOLDEN_CIRCLES = json.loads((Path(__file__).parent / "fixtures" / "golden_circles.json").read_text(encoding="utf-8"))
CIRCLE_FIELDS = ("x_m", "top_depth_m", "radius_m", "status")
CIRCLE_TOL_M = 1e-3


@pytest.mark.parametrize("sample", GOLDEN_CIRCLES["samples"], ids=[s["id"] for s in GOLDEN_CIRCLES["samples"]])
def test_golden_circles(golden_client, sample):
    assert GOLDEN_CIRCLES["model_sha256"] == GOLDEN["model_sha256"]
    body = golden_client.post("/run", data=golden_request(sample["id"])).json()
    got = body["detections"]
    assert [(d["id"], d["confidence"]) for d in got] == [(d["id"], d["confidence"]) for d in sample["detections"]]
    for have, want in zip(got, sample["detections"]):
        if want["circle"] is None:
            assert have["circle"] is None, f"detection {want['id']}"
            continue
        circle = have["circle"]
        assert circle is not None, f"detection {want['id']}"
        assert circle["status"] == want["circle"]["status"], f"detection {want['id']}"
        for name in ("x_m", "top_depth_m", "radius_m"):
            if want["circle"][name] is None:
                assert circle[name] is None, f"detection {want['id']} {name}"
            else:
                assert circle[name] == pytest.approx(want["circle"][name], abs=CIRCLE_TOL_M), (
                    f"detection {want['id']} {name}"
                )


# --- the 1.1 contract: a 1.1-style request gives the 1.1 values ----------------------
#
# tests/fixtures/golden_v1_1.json holds the responses of API 1.1.1 (commit
# 4c8e632) to the requests in V1_1_CASES, made with the real best.onnx: run_id
# and timings_ms dropped (they change every run), images stored as the SHA-256
# of their base64 text. The 1.1.1 tree was exported with `git archive 4c8e632`
# and run with this snippet; the request files come from v1_1_request in this
# (2.0) tree, written to a folder first:
#
#     # in this repo: python -c "from tests.test_golden import dump_v1_1_requests; dump_v1_1_requests('/tmp/req')"
#     # in the 1.1.1 tree, MODEL_PATH set:
#     import hashlib, json, os
#     from pathlib import Path
#     from fastapi.testclient import TestClient
#     from app.config import Settings
#     from app.main import create_app
#     folder = Path("/tmp/req"); cases = json.loads((folder / "cases.json").read_text())
#     model = Path(os.environ["MODEL_PATH"])
#     out = {"api_version": "1.1.1", "commit": "4c8e632",
#            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "cases": []}
#     # model_revision as conftest.make_client sets it, so model.revision compares equal.
#     with TestClient(create_app(Settings(model_path=model, model_revision="test"))) as client:
#         for case in cases:
#             files = case["file"] and {"file": (case["file"], (folder / case["file"]).read_bytes(),
#                                                "application/octet-stream")}
#             body = client.post("/run", data=case["data"], files=files or None).json()
#             body.pop("run_id"); body.pop("timings_ms")
#             body["images"] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in body["images"].items()}
#             out["cases"].append({"id": case["id"], "response": body})
#     Path(".../GPRadar-API/tests/fixtures/golden_v1_1.json").write_text(json.dumps(out, indent=1) + "\n")

V1_1_CASES = [
    {"id": "sample mendeley_utility_0028", "data": {"sample_id": "mendeley_utility_0028"}, "file": None},
    {"id": "sample mendeley_void_0045", "data": {"sample_id": "mendeley_void_0045"}, "file": None},
    {"id": "sample gprmax_field_400mhz_seed182", "data": {"sample_id": "gprmax_field_400mhz_seed182"}, "file": None},
    {"id": "upload mendeley_utility_0028.jpg", "data": {}, "file": "mendeley_utility_0028.jpg"},
    {"id": "upload mendeley_void_0045.jpg", "data": {}, "file": "mendeley_void_0045.jpg"},
    # tests.test_api.gprmax_bytes: a synthetic merged B-scan with no source position
    # (so no offset) and no frequency.
    {"id": "upload scan.out full", "data": {}, "file": "scan.out"},
    {"id": "upload scan.out detector", "data": {"mode": "detector"}, "file": "scan.out"},
]
# Raw records in "full" mode: 1.1 ran AGC, 2.2 runs SEC by default. Their values
# are compared on an explicit gain_method=agc request (the 1.1.1 run used the
# plain request, as 1.1 had no such field).
RAW_FULL_CASES = {"sample gprmax_field_400mhz_seed182", "upload scan.out full"}
GOLDEN_V1_1 = json.loads((Path(__file__).parent / "fixtures" / "golden_v1_1.json").read_text(encoding="utf-8"))
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "app" / "samples"


def v1_1_file_bytes(name, tmp_path):
    if name == "scan.out":
        from tests.test_api import gprmax_bytes

        return gprmax_bytes(tmp_path)
    return (SAMPLES_DIR / name).read_bytes()


def dump_v1_1_requests(folder):
    """Write V1_1_CASES (cases.json) and their upload files to ``folder``, for the 1.1.1 run."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in {case["file"] for case in V1_1_CASES if case["file"]}:
        (folder / name).write_bytes(v1_1_file_bytes(name, folder))
    (folder / "cases.json").write_text(json.dumps(V1_1_CASES, indent=1))


# Values that changed on purpose in 2.0 for sample runs: the manifest's metadata
# (source "sample") fills what the file leaves open (A3). Path -> new value; "*"
# stands for every detection. Everything else must match: floats through
# store_sample_results.values_match, and every other value exactly.
def v1_1_sample_changes(case_id, old):
    if case_id in ("sample mendeley_utility_0028", "sample mendeley_void_0045"):
        # Assumed 400 MHz and 50 ns: a time axis and a depth axis at the default velocity.
        return {
            "metadata.frequency_mhz.source": "sample",
            "metadata.time_window_ns": {"value": 50.0, "source": "sample"},
            "axes.y": {"unit": "ns", "min": 0.0, "max": 50.0},
            "axes.depth": {"unit": "m", "min": 0.0, "max": 2.5, "velocity_m_ns": 0.1},
        }
    if case_id == "sample gprmax_field_400mhz_seed182":
        # eps_r 7.393 from the manifest: velocity c / sqrt(7.393) instead of the 0.1 default.
        velocity = 0.299792458 / 7.393**0.5
        window = old["axes"]["y"]["max"]
        changes = {
            "metadata.velocity_m_ns": {"value": pytest.approx(velocity), "source": "sample"},
            "axes.depth": {"unit": "m", "min": 0.0, "max": pytest.approx(velocity * window / 2, abs=1e-4),
                           "velocity_m_ns": pytest.approx(velocity)},
        }
        for index, detection in enumerate(old["detections"]):
            changes[f"detections.{index}.apex.depth_m"] = pytest.approx(
                velocity * detection["apex"]["twt_ns"] / 2, abs=1e-4
            )
        return changes
    return {}


def _compare_v1_1(old, new, changes, path="", loose=False):
    if path in changes:
        assert new == changes[path], path
        return
    if isinstance(old, dict):
        for key, value in old.items():
            sub = f"{path}.{key}" if path else key
            assert key in new, f"2.0 lost the 1.1 field {sub}"
            _compare_v1_1(value, new[key], changes, sub, loose or key in store_sample_results.LOOSE_KEYS)
    elif isinstance(old, list) and path == "warnings":
        # The 1.1 warnings are all still there, in their order; 2.0 may add others.
        remaining = iter(new)
        assert all(any(w == n for n in remaining) for w in old), (old, new)
    elif isinstance(old, list):
        assert len(new) == len(old), path
        for index, (a, b) in enumerate(zip(old, new)):
            _compare_v1_1(a, b, changes, f"{path}.{index}", loose)
    else:
        assert store_sample_results.values_match(old, new, path, box=loose), (
            f"{path}: 1.1 gave {old!r}, 2.0 gives {new!r}"
        )


@pytest.mark.parametrize("case", V1_1_CASES, ids=[c["id"] for c in V1_1_CASES])
def test_v1_1_request_returns_the_v1_1_values(golden_client, case, tmp_path):
    import hashlib

    assert GOLDEN_V1_1["model_sha256"] == GOLDEN["model_sha256"]
    (stored,) = [c["response"] for c in GOLDEN_V1_1["cases"] if c["id"] == case["id"]]
    files = None
    if case["file"]:
        files = {"file": (case["file"], v1_1_file_bytes(case["file"], tmp_path), "application/octet-stream")}
    data = {**case["data"], **(AGC if case["id"] in RAW_FULL_CASES else {})}
    response = golden_client.post("/run", data=data, files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    assert {"run_id", "timings_ms"} <= set(body)
    assert {"read", "preprocess", "inference", "total"} <= set(body["timings_ms"])
    assert body["api_version"] == API_VERSION  # the one 1.1 value that must change
    body["images"] = {
        key: (value and hashlib.sha256(value.encode()).hexdigest()) for key, value in body["images"].items()
    }
    old = {key: value for key, value in stored.items() if key != "api_version"}
    _compare_v1_1(old, body, v1_1_sample_changes(case["id"], stored))


def _missing_1_1_fields(old, new, path=""):
    """1.1 field paths absent from ``new`` (lists: their first items)."""

    if isinstance(old, dict):
        missing = []
        for key, value in old.items():
            sub = f"{path}.{key}" if path else key
            missing += [sub] if key not in new else _missing_1_1_fields(value, new[key], sub)
        return missing
    if isinstance(old, list) and old and new and isinstance(old[0], dict):
        return _missing_1_1_fields(old[0], new[0], f"{path}.0")
    return []


@pytest.mark.parametrize("case_id", sorted(RAW_FULL_CASES))
def test_v1_1_request_on_a_raw_record_now_gets_sec_with_every_1_1_field(golden_client, case_id, tmp_path):
    (case,) = [c for c in V1_1_CASES if c["id"] == case_id]
    (stored,) = [c["response"] for c in GOLDEN_V1_1["cases"] if c["id"] == case_id]
    files = None
    if case["file"]:
        files = {"file": (case["file"], v1_1_file_bytes(case["file"], tmp_path), "application/octet-stream")}
    body = golden_client.post("/run", data=case["data"], files=files).json()
    assert body["processing"]["parameters"]["gain_method"] == "sec"
    assert _missing_1_1_fields(stored, body) == []
