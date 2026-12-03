"""Store each bundled sample's default /run result, or check the stored ones.

    MODEL_PATH=model/best.onnx MODEL_REVISION=<HF commit> \
        python scripts/store_sample_results.py --all
    python scripts/store_sample_results.py --id gprmax_pipe_1500mhz
    python scripts/store_sample_results.py --all --check

For each sample, runs the request POST /run would get with only sample_id
(default mode, no user metadata, every step, AGC, default migration) through
the same pipeline (pipeline.run_sample_default) and writes
app/samples/results/<id>.json: the exact RunResponse JSON, without
``stored``. The server serves a file only if its api_version and model repo
and revision match the running server, so set MODEL_REVISION (and
MODEL_PATH) as the server has them. The Docker build runs --all with the
image's own model.

--check recomputes instead of writing and exits 1 if any stored file differs.
Boxes (box_px, box_norm) and scores (confidence) match to an absolute 1e-4.
Other floats match when math.isclose allows relative 1e-5 and absolute 1e-3:
ONNX and BLAS differ across CPUs in the last decimals, and values are rounded
to 4 decimals. Strings, integers, booleans, statuses, reasons, kinds and list
lengths stay exact, so a different status or reason is always reported. run_id
and the timings_ms values change on every run and are not compared (their keys
are). A missing file is a difference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import pipeline  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.model import load_model  # noqa: E402
from app.readers import load_manifest  # noqa: E402
from app.schemas import RunResponse  # noqa: E402

BOX_TOLERANCE = 1e-4  # box_px, box_norm and confidence
FLOAT_REL_TOL = 1e-5  # other floats: cross-CPU ONNX/BLAS noise
FLOAT_ABS_TOL = 1e-3
LOOSE_KEYS = {"box_px", "box_norm", "confidence"}
# A different status or reason is a behaviour change, never a rounding difference.
EXACT_KEYS = {"status", "reason", "kind"}
SKIPPED_PATHS = {"run_id"}  # changes on every run
VALUES_SKIPPED_UNDER = "timings_ms"  # keys compared, values not


def values_match(stored, new, path="", *, box=False):
    """Whether two leaves are the same value on another CPU.

    ONNX and BLAS results differ across CPUs in the last decimals, and values
    are rounded to 4 decimals. Two floats therefore match when
    math.isclose(stored, new, rel_tol=1e-5, abs_tol=1e-3). Boxes (pixels and
    box_norm) and confidences keep the tighter absolute tolerance of 1e-4
    (box=True). Strings, integers and booleans stay exact, as do statuses,
    reasons and kinds: a different status or reason is a real behaviour change
    and is reported even when the numbers beside it are close. List lengths
    are compared by the caller, exactly.
    """

    key = path.rsplit(".", 1)[-1]
    if key in EXACT_KEYS or not (isinstance(stored, float) and isinstance(new, float)):
        return stored == new
    if box:
        return math.isclose(stored, new, rel_tol=0.0, abs_tol=BOX_TOLERANCE)
    return math.isclose(stored, new, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL)


def compute(entry, settings, model):
    """The default /run response of one sample, as the API sends it."""

    result = pipeline.run_sample_default(entry, settings, model, uuid.uuid4().hex)
    result.pop("_size_class")
    return RunResponse.model_validate(result).model_dump(exclude_unset=True)


def write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def differences(stored, new, path="", loose=False):
    """Human-readable differences between a stored and a new response."""

    if path in SKIPPED_PATHS:
        return []
    if isinstance(stored, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(stored) ^ set(new)):
            side = "only stored" if key in stored else "only new"
            out.append(f"{path}.{key}: {side}" if path else f"{key}: {side}")
        if path == VALUES_SKIPPED_UNDER:
            return out
        for key in stored.keys() & new.keys():
            child = f"{path}.{key}" if path else key
            out += differences(stored[key], new[key], child, loose or key in LOOSE_KEYS)
        return out
    if isinstance(stored, list) and isinstance(new, list):
        if len(stored) != len(new):
            return [f"{path}: {len(stored)} items stored, {len(new)} now"]
        out = []
        for index, (a, b) in enumerate(zip(stored, new)):
            out += differences(a, b, f"{path}.{index}", loose)
        return out
    if values_match(stored, new, path, box=loose):
        return []
    return [f"{path}: stored {_show(stored)}, now {_show(new)}"]


def _show(value):
    # Base64 images are long: their start and length are enough to see a change.
    if isinstance(value, str) and len(value) > 60:
        return f"{value[:20]!r}... ({len(value)} chars)"
    return repr(value)


def store(sample_ids, settings=None, model=None, check=False, out=print):
    """Write (or, with ``check``, compare) the stored result of each sample.

    Returns the number of samples whose stored file differs (0 when writing).
    """

    settings = settings or load_settings()
    model = model or load_model(settings)
    manifest = load_manifest(settings.samples_dir)
    unknown = [sample_id for sample_id in sample_ids if sample_id not in manifest]
    if unknown:
        raise SystemExit(f"unknown sample id(s): {', '.join(unknown)}")
    failed = 0
    for sample_id in sample_ids:
        body = compute(manifest[sample_id], settings, model)
        path = pipeline.stored_result_path(settings.samples_dir, sample_id)
        if not check:
            write(path, body)
            out(f"{sample_id}: wrote {path} ({path.stat().st_size} bytes, {len(body['detections'])} detections)")
            continue
        if not path.is_file():
            failed += 1
            out(f"{sample_id}: DIFFERS\n  no stored file {path}")
            continue
        found = differences(json.loads(path.read_text(encoding="utf-8")), body)
        if found:
            failed += 1
            out(f"{sample_id}: DIFFERS")
            for line in found[:50]:
                out(f"  {line}")
            if len(found) > 50:
                out(f"  ... and {len(found) - 50} more")
        else:
            out(f"{sample_id}: ok")
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--id", help="one sample id")
    which.add_argument("--all", action="store_true", help="every sample in the manifest")
    parser.add_argument("--check", action="store_true", help="recompute and compare; write nothing")
    args = parser.parse_args(argv)

    settings = load_settings()
    sample_ids = list(load_manifest(settings.samples_dir)) if args.all else [args.id]
    failed = store(sample_ids, settings, check=args.check)
    if args.check:
        print(f"{len(sample_ids) - failed} of {len(sample_ids)} stored results match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
