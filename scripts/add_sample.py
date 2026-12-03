"""Add a bundled sample from the GPRadar repository and store its result.

    python scripts/add_sample.py --gpradar ../GPRadar \
        --file data/sample/mendeley/images/utility_0031.jpg \
        --id mendeley_utility_0031 --name "Utility 2 (Mendeley)" \
        --kind image --default-mode detector \
        --citation "Mojahid et al. (2025), ..." --licence "CC BY 4.0" \
        --description "Real utility B-scan image ..." \
        --metadata frequency_mhz=400 time_window_ns=50 trace_spacing_m=null \
        --note "Frequency and time window assumed ..."

Refuses, before changing anything:
- an id already in the manifest, or a file name already in app/samples/;
- a file outside the GPRadar repository, or one the API cannot read;
- a file over the upload limits (MAX_IMAGE_MB for images, MAX_RAW_MB else);
- a Mendeley image from the locked test split: any file whose name, id (with
  or without "mendeley_") or md5 is a split == "test" row of GPRadar
  data/splits/mendeley_originals.csv.

Then copies the file to app/samples/<id><suffix>, appends the manifest entry
(source: the path in GPRadar and the GPRadar version from its CITATION.cff)
and stores the sample's result (store_sample_results.py; set MODEL_PATH and
MODEL_REVISION as for that script). Prints the entry and the stored
detections. If storing fails, the copy and the manifest entry are undone.

--kind: image, gprmax (a gprMax simulation, .out/.h5 or a GPRadar .npz),
field (a real raw radar record in a GPRadar .npz) or npz (same as gprmax).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import store_sample_results  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.readers import SNIFF_BYTES, read_path, sniff  # noqa: E402
from app.schemas import Sample, SampleMetadata  # noqa: E402

KINDS = {"image": "image", "gprmax": "gprmax", "npz": "gprmax", "field": "field"}
SPLITS_CSV = Path("data") / "splits" / "mendeley_originals.csv"
METADATA_KEYS = [name for name in SampleMetadata.model_fields if name != "note"]


class Refused(Exception):
    """The sample cannot be added; nothing was changed."""


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gpradar_version(gpradar):
    """The version line of GPRadar's CITATION.cff, as "v2.0.0"."""

    cff = Path(gpradar) / "CITATION.cff"
    if not cff.is_file():
        raise Refused(f"no CITATION.cff in {gpradar}: is --gpradar the GPRadar repository?")
    match = re.search(r"^version:\s*[\"']?([^\"'\s]+)", cff.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise Refused(f"{cff} has no version line")
    return f"v{match.group(1)}"


def test_split(gpradar):
    """(ids, md5s) of the split == "test" rows of mendeley_originals.csv."""

    path = Path(gpradar) / SPLITS_CSV
    if not path.is_file():
        raise Refused(f"{path} not found: the test-split check needs it")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"].strip() == "test"]
    return {row["id"].strip() for row in rows}, {row["md5"].strip().lower() for row in rows}


def parse_metadata(pairs, note):
    """SampleMetadata dict from key=value pairs ("null" for unknown), or None."""

    if not pairs and note is None:
        return None
    if note is None:
        raise Refused("--metadata needs --note (what the values are and where they come from)")
    meta = {}
    for pair in pairs or []:
        key, sep, text = pair.partition("=")
        if not sep or key not in METADATA_KEYS:
            raise Refused(f"--metadata takes key=value with key one of: {', '.join(METADATA_KEYS)}")
        try:
            meta[key] = None if text.strip().lower() == "null" else float(text)
        except ValueError:
            raise Refused(f"--metadata {key}: {text!r} is not a number or null") from None
    meta["note"] = note
    meta = SampleMetadata.model_validate(meta).model_dump(exclude_unset=True)
    # Whole numbers as the existing entries write them (400, not 400.0).
    return {key: int(v) if isinstance(v, float) and v.is_integer() else v for key, v in meta.items()}


def check_file(path, kind, settings):
    """Refuse a file over the upload limits or that does not read as ``kind``."""

    with path.open("rb") as handle:
        file_type = sniff(handle.read(SNIFF_BYTES))
    if file_type in ("png", "jpeg"):
        limit, expected = settings.max_image_bytes, "image"
    elif file_type in ("gprmax", "npz"):
        limit, expected = settings.max_raw_bytes, "record"
    else:
        raise Refused(f"{path.name} is not a PNG, JPEG, gprMax HDF5 or .npz file")
    if (kind == "image") != (expected == "image"):
        raise Refused(f"{path.name} is {'an image' if expected == 'image' else 'a radar record'}, not --kind {kind}")
    size = path.stat().st_size
    if size > limit:
        raise Refused(f"{path.name} is {size} bytes; the upload limit for this type is {limit} bytes")
    try:
        read_path(path, settings, allow_npz=True)
    except Exception as exc:  # the API's own reader decides
        raise Refused(f"the API cannot read {path.name}: {exc}") from None


def add_sample(args, settings=None, out=print, model=None):
    """Check, copy, register and store one sample. Returns the manifest entry."""

    settings = settings or load_settings()
    samples_dir = Path(args.samples_dir) if args.samples_dir else Path(settings.samples_dir)
    settings = settings.with_overrides(samples_dir=samples_dir)
    manifest_path = samples_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(entry["id"] == args.id for entry in manifest["samples"]):
        raise Refused(f"sample id {args.id!r} already exists")
    if not re.fullmatch(r"[a-z0-9_]+", args.id):
        raise Refused("ids use lower-case letters, digits and underscores only")

    gpradar = Path(args.gpradar).resolve()
    source_path = (gpradar / args.file).resolve()
    if gpradar not in source_path.parents:
        raise Refused("--file must be a path inside the GPRadar repository")
    if not source_path.is_file():
        raise Refused(f"{args.file} not found in {gpradar}")
    kind = KINDS[args.kind]

    test_ids, test_md5s = test_split(gpradar)
    stem = source_path.stem
    names = {stem, args.id, args.id.removeprefix("mendeley_")}
    if names & test_ids or md5_file(source_path) in test_md5s:
        raise Refused(f"{args.file} is in the Mendeley test split (data/splits/mendeley_originals.csv)")

    check_file(source_path, kind, settings)
    target = samples_dir / f"{args.id}{source_path.suffix.lower()}"
    if target.exists():
        raise Refused(f"{target.name} already exists in {samples_dir}")

    relative = source_path.relative_to(gpradar).as_posix()
    entry = {
        "id": args.id,
        "name": args.name,
        "kind": kind,
        "file": target.name,
        "default_mode": args.default_mode,
        "featured": args.featured,
        "citation": args.citation,
        "licence": args.licence,
        "source": f"GPRadar {relative} at {gpradar_version(gpradar)}",
        "description": args.description,
    }
    metadata = parse_metadata(args.metadata, args.note)
    if metadata is not None:
        entry["metadata"] = metadata
    Sample.model_validate({key: value for key, value in entry.items() if key != "file"})

    original = manifest_path.read_text(encoding="utf-8")
    shutil.copyfile(source_path, target)
    manifest["samples"].append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        store_sample_results.store([args.id], settings, model=model, out=out)
    except BaseException:
        manifest_path.write_text(original, encoding="utf-8")
        target.unlink(missing_ok=True)
        raise

    out(json.dumps(entry, indent=2, ensure_ascii=False))
    stored = json.loads(store_sample_results.pipeline.stored_result_path(samples_dir, args.id).read_text("utf-8"))
    out(f"stored result: {len(stored['detections'])} detection(s)")
    for detection in stored["detections"]:
        box = detection["box_px"]
        circle = detection.get("circle") or {}
        out(
            f"  #{detection['id']} conf {detection['confidence']:.3f} box_px "
            f"({box['x_min']:.1f}, {box['y_min']:.1f}, {box['x_max']:.1f}, {box['y_max']:.1f}) "
            f"circle {circle.get('status', 'none')}"
        )
    return entry


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpradar", required=True, help="path to the GPRadar repository")
    p.add_argument("--file", required=True, help="the file's path inside the GPRadar repository")
    p.add_argument("--id", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True, choices=sorted(KINDS))
    p.add_argument("--default-mode", required=True, choices=["detector", "full"])
    p.add_argument("--citation", required=True)
    p.add_argument("--licence", required=True)
    p.add_argument("--description", required=True, help="one or two sentences for GET /samples")
    p.add_argument("--metadata", nargs="*", metavar="KEY=VALUE", help=f"keys: {', '.join(METADATA_KEYS)}")
    p.add_argument("--note", help="SampleMetadata.note; needed with --metadata")
    p.add_argument("--featured", action="store_true", help="list it in plain GET /samples (default: catalog only)")
    p.add_argument("--samples-dir", help=argparse.SUPPRESS)  # tests: a copy of app/samples
    return p


def main(argv=None, out=print, model=None):
    args = parser().parse_args(argv)
    try:
        add_sample(args, out=out, model=model)
    except Refused as exc:
        out(f"refused: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
