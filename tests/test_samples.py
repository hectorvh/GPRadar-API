"""Bundled samples (2.1.0): stored results, GET /samples/{id}/result, the catalog, add_sample."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from app.config import API_VERSION, ROOT, SAMPLES_DIR, Settings
from app.model import load_model
from app.pipeline import stored_result_path
from app.readers import load_manifest
from app.schemas import RunResponse, Sample
from tests.test_api import FEATURED_IDS, SAMPLE_IDS, assert_error, png_bytes


def load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


store_sample_results = load_script("store_sample_results")
add_sample = load_script("add_sample")

MANIFEST = load_manifest(SAMPLES_DIR)
NEW_SAMPLE_FIELDS = {"featured", "licence", "source", "has_stored_result"}
# The catalog: in GET /samples only with ?include=catalog.
CATALOG_NAMES = {
    "mendeley_utility_0031": "Utility 2 (Mendeley)",
    "mendeley_utility_0156": "Utility 3 (Mendeley)",
    "mendeley_void_0068": "Void 2 (Mendeley)",
    "mendeley_intact_0002": "No target (Mendeley)",
    "mendeley_intact_0005": "No target 2 (Mendeley)",
    "gprmax_pipe_1500mhz": "1 cm pipe, 1.5 GHz (gprMax)",
    "usgs_dinner_point_0000_0299": "Dinner Point Ave (USGS)",
}

# GET /samples as API 2.0.0 sent it (from the v2.0.0 code and manifest).
_MENDELEY_CITATION = (
    "Mojahid et al. (2025), Intelligent recognition of subsurface utilities and voids using "
    "ground-penetrating radar and deep learning techniques: Data of GPR profiles images, Mendeley "
    "Data, DOI 10.17632/ww7fd9t325.1. Licence: CC BY 4.0."
)
_MENDELEY_METADATA = {
    "frequency_mhz": 400.0, "time_window_ns": 50.0, "trace_spacing_m": None, "velocity_m_ns": None,
    "eps_r": None, "tx_rx_offset_m": None,
    "note": "Frequency and time window assumed from the dataset description and the API defaults; "
            "trace spacing unknown.",
}
SAMPLES_V2_0 = [
    {
        "id": "mendeley_utility_0028", "name": "Utility (Mendeley)", "kind": "image", "default_mode": "detector",
        "citation": _MENDELEY_CITATION,
        "description": "Real utility B-scan image (224 x 224 px) from the Mendeley GPR dataset, train split, "
                       "with 1 hand-labelled target box.",
        "metadata": _MENDELEY_METADATA,
    },
    {
        "id": "mendeley_void_0045", "name": "Void (Mendeley)", "kind": "image", "default_mode": "detector",
        "citation": _MENDELEY_CITATION,
        "description": "Real void B-scan image (332 x 227 px) from the Mendeley GPR dataset, train split, "
                       "with 1 hand-labelled target box.",
        "metadata": _MENDELEY_METADATA,
    },
    {
        "id": "gprmax_field_400mhz_seed182", "name": "400 MHz (gprMax)", "kind": "gprmax", "default_mode": "full",
        "citation": "Simulated with gprMax (Warren et al. 2016)",
        "description": "Simulated 400 MHz B-scan over a 5 m profile with 1 visible buried target, from the "
                       "validation scenes.",
        "metadata": {
            "frequency_mhz": 400.0, "time_window_ns": 47.128861966179635, "trace_spacing_m": 0.05,
            "velocity_m_ns": None, "eps_r": 7.393, "tx_rx_offset_m": 0.1625,
            "note": "From the simulation; eps_r is the effective value above the target.",
        },
    },
]


def stored_file(sample_id):
    return json.loads(stored_result_path(SAMPLES_DIR, sample_id).read_text(encoding="utf-8"))


STORED_REVISION = stored_file(SAMPLE_IDS[0])["model"]["revision"]


@pytest.fixture
def stored_client(make_client):
    """A client whose model revision is the stored results' (as in the Docker image)."""

    with make_client(model_revision=STORED_REVISION) as client:
        yield client


def needs_real_model(real_model):
    if not real_model:
        pytest.skip("real best.onnx not available (set MODEL_PATH or put it in model/best.onnx)")


# --- the stored files -------------------------------------------------------------------


@pytest.mark.parametrize("sample_id", SAMPLE_IDS)
def test_every_sample_has_a_stored_result(sample_id):
    body = stored_file(sample_id)
    RunResponse.model_validate(body)
    assert body["api_version"] == API_VERSION
    assert body["model"]["revision"] == STORED_REVISION and len(STORED_REVISION) == 40
    assert body["input"]["filename"] == MANIFEST[sample_id]["file"]
    assert "stored" not in body  # added when served


def test_stored_results_pass_the_check(model_path, real_model):
    needs_real_model(real_model)
    lines = []
    settings = Settings(model_path=model_path, model_revision=STORED_REVISION)
    failed = store_sample_results.store(SAMPLE_IDS, settings, check=True, out=lines.append)
    assert failed == 0, "\n".join(lines)
    assert lines == [f"{sample_id}: ok" for sample_id in SAMPLE_IDS]


def test_check_reports_a_changed_score_and_ignores_run_id_and_timings():
    stored = stored_file("gprmax_field_400mhz_seed182")
    new = json.loads(json.dumps(stored))
    new["run_id"], new["timings_ms"]["total"] = "other", 1.0
    new["detections"][0]["confidence"] += 5e-5  # within the 1e-4 score tolerance
    new["detections"][0]["circle"]["x_m"] += 1e-4  # within the float tolerance (abs 1e-3)
    assert store_sample_results.differences(stored, new) == []
    new["detections"][0]["confidence"] += 1e-3  # past 1e-4
    new["detections"][0]["circle"]["x_m"] += 0.01  # past the float tolerance
    found = store_sample_results.differences(stored, new)
    assert sorted(line.split(":")[0] for line in found) == [
        "detections.0.circle.x_m",
        "detections.0.confidence",
    ]


def test_usgs_circles_wider_than_10_m_are_not_ok():
    """A fitted radius above 10 m is unresolved or a poor fit, and it has a reason."""

    offending = []
    for detection in stored_file("usgs_dinner_point_0000_0299")["detections"]:
        circle = detection.get("circle") or {}
        radius = circle.get("radius_m")
        if radius is None or radius <= 10:
            continue
        status, reason = circle.get("status"), circle.get("reason")
        if status in {"radius_unresolved", "poor_fit"} and reason:
            continue
        offending.append({"id": detection["id"], "radius_m": radius, "status": status, "reason": reason})
    assert offending == []


# --- GET /samples/{id}/result and the /run shortcut ---------------------------------------


def test_result_equals_a_live_run_of_the_default_setup(stored_client, make_client, real_model):
    needs_real_model(real_model)
    with make_client() as live_client:  # revision "test": no stored results, every run is computed
        for sample_id in SAMPLE_IDS:
            response = stored_client.get(f"/samples/{sample_id}/result")
            assert response.status_code == 200, response.text
            stored = response.json()
            assert stored.pop("stored") is True
            live = live_client.post("/run", data={"sample_id": sample_id}).json()
            assert "stored" not in live
            live["model"]["revision"] = STORED_REVISION
            assert store_sample_results.differences(stored, live) == [], sample_id


@pytest.mark.parametrize("sample_id", SAMPLE_IDS)
def test_default_run_returns_the_stored_result(stored_client, sample_id):
    body = stored_client.post("/run", data={"sample_id": sample_id}).json()
    assert RunResponse.model_validate(body).stored is True
    expected = stored_file(sample_id)
    assert body.pop("run_id") != expected.pop("run_id")  # this run's own id
    assert body.pop("stored") is True
    assert body == expected


def test_stored_results_use_the_default_gain():
    # 2.2.0: SEC on raw records in "full" mode; images (detector mode) run no gain.
    for sample_id, entry in MANIFEST.items():
        parameters = stored_file(sample_id)["processing"]["parameters"]
        expected = "sec" if entry["default_mode"] == "full" else None
        assert parameters["gain_method"] == expected, sample_id
        assert not any("SEC was validated" in w for w in stored_file(sample_id)["warnings"]), sample_id


def test_default_setup_sent_explicitly_is_still_stored(stored_client):
    every_step = json.dumps(["time_zero", "dewow", "background", "bandpass", "gain"])
    for data in (
        {"sample_id": "gprmax_field_400mhz_seed182", "mode": "full", "metadata": "{}", "steps": every_step},
        {"sample_id": "gprmax_field_400mhz_seed182", "gain_method": "sec"},  # the default gain since 2.2.0
        {"sample_id": "mendeley_utility_0028", "mode": "detector", "steps": every_step},
    ):
        assert stored_client.post("/run", data=data).json().get("stored") is True, data


@pytest.mark.parametrize(
    "data",
    [
        {"sample_id": "gprmax_field_400mhz_seed182", "migrate": "false"},
        {"sample_id": "gprmax_field_400mhz_seed182", "migrate": "true"},
        {"sample_id": "gprmax_field_400mhz_seed182", "mode": "detector"},
        {"sample_id": "gprmax_field_400mhz_seed182", "steps": '["dewow", "gain"]'},
        {"sample_id": "gprmax_field_400mhz_seed182", "gain_method": "agc"},
        {"sample_id": "gprmax_field_400mhz_seed182", "sec_power": "1"},
        {"sample_id": "mendeley_utility_0028", "metadata": '{"eps_r": 6}'},
        {"sample_id": "mendeley_utility_0028", "gain_method": "sec"},  # detector mode: adds a warning
        {"sample_id": "usgs_dinner_point_0000_0299", "mode": "detector"},
    ],
)
def test_a_non_default_run_is_computed(stored_client, data):
    response = stored_client.post("/run", data=data)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "stored" not in body and RunResponse.model_validate(body).stored is False


def test_result_for_an_unknown_id_is_404(client):
    assert_error(client.get("/samples/no_such_sample/result"), 404, "not_found")


def test_result_without_a_stored_file_is_409(make_client, tmp_path):
    samples = tmp_path / "samples"
    shutil.copytree(SAMPLES_DIR, samples)
    stored_result_path(samples, "mendeley_void_0045").unlink()
    with make_client(samples_dir=samples, model_revision=STORED_REVISION) as client:
        assert_error(client.get("/samples/mendeley_void_0045/result"), 409, "not_ready")
        assert client.get("/samples/mendeley_utility_0028/result").status_code == 200
        items = {item["id"]: item for item in client.get("/samples").json()}
        assert items["mendeley_void_0045"]["has_stored_result"] is False
        assert items["mendeley_utility_0028"]["has_stored_result"] is True
        # /run computes it as before.
        body = client.post("/run", data={"sample_id": "mendeley_void_0045"}).json()
        assert "stored" not in body and body["input"]["filename"] == "mendeley_void_0045.jpg"


def test_a_result_made_with_another_model_is_not_served(client):
    # The test client's model revision is "test": the stored files are not its own.
    assert_error(client.get("/samples/mendeley_utility_0028/result"), 409, "not_ready")
    assert all(not item["has_stored_result"] for item in client.get("/samples?include=catalog").json())


# --- GET /samples: featured by default, the catalog on request ------------------------------


def test_samples_default_is_the_2_0_list_plus_the_new_fields(stored_client):
    items = stored_client.get("/samples").json()
    assert [item["id"] for item in items] == FEATURED_IDS == [s["id"] for s in SAMPLES_V2_0]
    for item, old in zip(items, SAMPLES_V2_0):
        assert set(item) - set(old) == NEW_SAMPLE_FIELDS
        assert {key: value for key, value in item.items() if key not in NEW_SAMPLE_FIELDS} == old
        assert item["featured"] is True and item["has_stored_result"] is True


def test_samples_with_the_catalog(stored_client):
    items = stored_client.get("/samples?include=catalog").json()
    assert [item["id"] for item in items] == SAMPLE_IDS
    for item in items:
        sample = Sample.model_validate(item)
        assert sample.featured is (sample.id in FEATURED_IDS)
        assert sample.licence and sample.source.startswith("GPRadar data/sample/") and " at v" in sample.source
        assert sample.has_stored_result is True
    names = {item["id"]: item["name"] for item in items if not item["featured"]}
    assert names == CATALOG_NAMES
    assert stored_client.get("/samples").json() == items[: len(FEATURED_IDS)]


def test_bad_include_is_400(client):
    assert_error(client.get("/samples?include=everything"), 400, "bad_request")


def test_sample_kinds():
    kinds = {sample_id: entry["kind"] for sample_id, entry in MANIFEST.items()}
    assert kinds["usgs_dinner_point_0000_0299"] == "field"
    assert {kind for sample_id, kind in kinds.items() if sample_id != "usgs_dinner_point_0000_0299"} == {
        "image", "gprmax"
    }


def test_field_sample_runs_as_a_raw_record(client):
    body = RunResponse.model_validate(client.post("/run", data={"sample_id": "usgs_dinner_point_0000_0299"}).json())
    assert body.input.kind == "gprmax"  # /run reports every npz input as "gprmax"
    assert body.mode == "full" and body.images.raw_png
    assert body.metadata.frequency_mhz.value == 80 and body.metadata.frequency_mhz.source == "file"
    assert body.metadata.tx_rx_offset_m.value == 0.48 and body.metadata.tx_rx_offset_m.source == "sample"


def test_catalog_descriptions():
    for sample_id in CATALOG_NAMES:
        description = MANIFEST[sample_id]["description"]
        if sample_id.startswith("mendeley_"):
            assert "train split" in description
        if "intact" in sample_id:
            assert "no target" in description
    assert "detector finds nothing" in MANIFEST["gprmax_pipe_1500mhz"]["description"]


# --- scripts/add_sample.py -----------------------------------------------------------------


@pytest.fixture
def gpradar(tmp_path):
    """A minimal GPRadar tree: CITATION.cff, the Mendeley split table and three PNGs."""

    root = tmp_path / "GPRadar"
    (root / "data" / "splits").mkdir(parents=True)
    (root / "data" / "sample").mkdir(parents=True)
    (root / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: 2.0.0\n', encoding="utf-8")
    test_png, other_png = png_bytes(64, 48), png_bytes(80, 40)
    (root / "data" / "sample" / "intact_0001.png").write_bytes(test_png)
    (root / "data" / "sample" / "renamed.png").write_bytes(test_png)  # a test image under another name
    (root / "data" / "sample" / "intact_0002.png").write_bytes(other_png)
    import hashlib

    (root / "data" / "splits" / "mendeley_originals.csv").write_text(
        "id,path,class,group_id,split,md5\n"
        f"intact_0001,intact/1.JPG,intact,g0000,test,{hashlib.md5(test_png).hexdigest()}\n"
        f"intact_0002,intact/2.JPG,intact,g0001,train,{hashlib.md5(other_png).hexdigest()}\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def samples_copy(tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir()
    shutil.copy(SAMPLES_DIR / "manifest.json", folder / "manifest.json")
    return folder


def add_args(gpradar, samples_dir, file, sample_id):
    return [
        "--gpradar", str(gpradar), "--file", file, "--id", sample_id, "--name", "Test", "--kind", "image",
        "--default-mode", "detector", "--citation", "Test citation", "--licence", "CC BY 4.0",
        "--description", "A test image.", "--samples-dir", str(samples_dir),
    ]


@pytest.mark.parametrize(
    "file, sample_id",
    [
        ("data/sample/intact_0001.png", "mendeley_intact_0001"),  # by file name and id
        ("data/sample/intact_0001.png", "some_other_id"),  # by file name
        ("data/sample/renamed.png", "mendeley_renamed"),  # by md5
        ("data/sample/intact_0002.png", "mendeley_intact_0001"),  # by id
    ],
)
def test_add_sample_refuses_a_test_split_image(gpradar, samples_copy, file, sample_id):
    before = (samples_copy / "manifest.json").read_text(encoding="utf-8")
    lines = []
    assert add_sample.main(add_args(gpradar, samples_copy, file, sample_id), out=lines.append) == 2
    assert lines and lines[0].startswith("refused:") and "test split" in lines[0]
    assert (samples_copy / "manifest.json").read_text(encoding="utf-8") == before
    assert sorted(p.name for p in samples_copy.iterdir()) == ["manifest.json"]


def test_add_sample_refuses_an_existing_id(gpradar, samples_copy):
    lines = []
    args = add_args(gpradar, samples_copy, "data/sample/intact_0002.png", "mendeley_utility_0028")
    assert add_sample.main(args, out=lines.append) == 2
    assert lines == ["refused: sample id 'mendeley_utility_0028' already exists"]


def test_add_sample_refuses_a_file_over_the_upload_limit(gpradar, samples_copy, monkeypatch):
    monkeypatch.setenv("MAX_IMAGE_MB", "0.00001")  # 10 bytes
    lines = []
    args = add_args(gpradar, samples_copy, "data/sample/intact_0002.png", "mendeley_extra")
    assert add_sample.main(args, out=lines.append) == 2
    assert "upload limit" in lines[0]


def test_add_sample_copies_registers_and_stores(gpradar, samples_copy, model_path):
    settings = Settings(model_path=model_path, model_revision="test")
    args = add_sample.parser().parse_args(
        add_args(gpradar, samples_copy, "data/sample/intact_0002.png", "mendeley_extra")
        + ["--metadata", "frequency_mhz=400", "time_window_ns=50", "trace_spacing_m=null", "--note", "Assumed."]
    )
    lines = []
    entry = add_sample.add_sample(args, settings=settings, out=lines.append, model=load_model(settings))
    assert entry["source"] == "GPRadar data/sample/intact_0002.png at v2.0.0"
    assert entry["featured"] is False and entry["file"] == "mendeley_extra.png"
    assert entry["metadata"] == {"frequency_mhz": 400, "time_window_ns": 50, "trace_spacing_m": None, "note": "Assumed."}
    manifest = load_manifest(samples_copy)
    assert manifest["mendeley_extra"] == entry
    assert (samples_copy / "mendeley_extra.png").read_bytes() == (gpradar / "data/sample/intact_0002.png").read_bytes()
    stored = json.loads(stored_result_path(samples_copy, "mendeley_extra").read_text(encoding="utf-8"))
    RunResponse.model_validate(stored)
    assert any(line.startswith("stored result:") for line in lines)
