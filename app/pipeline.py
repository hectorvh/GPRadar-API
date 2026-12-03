"""From a read input to the image the model sees, and the full /run job (plan 2.5).

Raw record (gprMax upload or bundled .npz), mode "full": the GPRadar chain
(time zero, dewow, mean-trace removal, band-pass, gain; windows of three
periods of the centre frequency) on the whole record, robust 8-bit scaling
of the whole record, then a Pillow bilinear resize of that 8-bit image to
224 x 224, whatever the record's shape. This is exactly
GPRadar 07a ``processed_image`` (the rule that made golden.json), in the same
order: process -> robust_to_uint8 -> Image.fromarray(..., "L").resize((224,
224), BILINEAR). The training crops were also resized to 224 x 224 with
bilinear resampling (05a), so the model has only seen squeezed or stretched
aspect ratios like this. A gprMax record is therefore never tiled.

Raw record, mode "detector": robust 8-bit scaling only, with a warning.
Image, mode "detector": the 8-bit grey image as is (the default).
Image, mode "full": pixels mapped to amplitude (v - 128) / 128, dt from the
time window (default 50 ns), then dewow, background removal, band-pass and
AGC (no time zero), robust 8-bit scaling; allowed with a warning.

In "full" mode the request may pick a subset of the chain (``steps``; the
order is always fixed) and the gain. Since 2.2.0 the default gain is SEC for
raw records and stays AGC for images; gain_method "agc" gives the 1.1 chain
on raw records. The chain is GPRadar 02b ``run_chain``; with every step and
AGC it is the 1.1 chain (07a ``processed_image``), bit for bit.

After detection each box gets a circle (app/fit.py, GPRadar 09a), fitted on
the full-resolution record: the processed float record in "full" mode, the
unprocessed record in "detector" mode, the grey image for images. Then, when
trace spacing and time window are known, the record is migrated
(app/migration.py, GPRadar 09c) for a third image and a focus per circle.

A bundled sample's default request (``is_default_setup``) is answered from
its stored result, made by ``run_sample_default`` (scripts/
store_sample_results.py, also run in the Docker build).
"""

from __future__ import annotations

import base64
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import axes
from . import fit as fit_module
from . import migration
from .config import API_VERSION
from .detect import detect_tiled
from .errors import ApiError
from .gpr import preprocessing
from .gpr.chain import process_scene_array, processing_windows, robust_to_uint8
from .readers import ImageInput, read_path

RAW_IMAGE_SIZE = 224  # GPRadar 07a IMAGE_SIZE: raw records become 224 x 224
IMAGE_DEFAULT_WINDOW_NS = 50.0  # the Mendeley 400 MHz setting
DISPLAY_MAX_WIDTH = 2000

WARN_IMAGE_FULL = (
    "This looks like an image. Preprocessing an already processed image can degrade detection."
)
WARN_RAW_DETECTOR = "raw data without preprocessing; detections will be poor"
WARN_DEPTH = "Depth uses a constant velocity and is approximate."
WARN_STEPS_DETECTOR = "steps are ignored in detector mode"
WARN_GAIN_DETECTOR = "gain settings are ignored in detector mode"
WARN_GAIN_NOT_RUN = 'gain settings are ignored because "gain" is not in steps'
WARN_SEC_WITH_AGC = 'SEC settings are ignored because gain_method is "agc"'

STEPS = preprocessing.CHAIN_STEPS  # the fixed order
RESULTS_DIRNAME = "results"  # stored sample results: <samples dir>/results/<id>.json
GAIN_METHODS = ("agc", "sec")
# The gain when the request sends no gain_method (2.2.0): SEC for raw records;
# images keep AGC (their time axis is only assumed, which SEC depends on).
DEFAULT_GAIN = {"raw": "sec", "image": "agc"}
# SEC form fields: (low, high) inclusive and the default; names as run_chain's arguments.
SEC_FIELDS = {
    "sec_attenuation_db_m": (0.0, 100.0, 2.0, "attenuation_db_m"),
    "sec_max_gain_db": (0.0, 120.0, 60.0, "max_gain_db"),
    "sec_power": (0.0, 2.0, 1.0, "power"),
}
SKIP_NOT_REQUESTED = "not requested"
SKIP_IMAGE_TIME_ZERO = "no time zero for images"
SKIP_DETECTOR = "detector mode"


@dataclass(frozen=True)
class ProcessingOptions:
    """The processing form fields of one /run, checked but not yet applied."""

    steps: tuple = STEPS
    steps_sent: bool = False
    gain_method: str | None = None  # None: DEFAULT_GAIN for the record's kind
    gain_method_sent: bool = False
    sec: dict = field(default_factory=lambda: {name: spec[2] for name, spec in SEC_FIELDS.items()})
    sec_sent: tuple = ()
    migrate: bool | None = None  # None: migrate when trace spacing and time window are known


def parse_processing_options(form):
    """ProcessingOptions from the form's text values (missing = None). Raises ApiError("bad_request")."""

    def text(name):
        value = form.get(name)
        if value is not None and not isinstance(value, str):
            raise ApiError("bad_request", f"{name} must be a text field")
        return value.strip() if value is not None and value.strip() else None

    options = {}
    steps_text = text("steps")
    if steps_text is not None:
        try:
            steps = json.loads(steps_text)
        except json.JSONDecodeError:
            steps = None
        if not isinstance(steps, list) or not all(isinstance(step, str) for step in steps):
            raise ApiError("bad_request", f"steps must be a JSON array of step names: {', '.join(STEPS)}")
        unknown = sorted(set(steps) - set(STEPS))
        if unknown:
            raise ApiError("bad_request", f"unknown step(s): {', '.join(unknown)[:200]}; allowed: {', '.join(STEPS)}")
        # The request's order is ignored: the chain always runs in the fixed order.
        options["steps"] = tuple(step for step in STEPS if step in steps)
        options["steps_sent"] = True

    method = text("gain_method")
    if method is not None:
        if method.lower() not in GAIN_METHODS:
            raise ApiError("bad_request", "gain_method must be 'agc' or 'sec'")
        options["gain_method"] = method.lower()
        options["gain_method_sent"] = True

    sec, sent = {name: spec[2] for name, spec in SEC_FIELDS.items()}, []
    for name, (low, high, _default, _arg) in SEC_FIELDS.items():
        value = text(name)
        if value is None:
            continue
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if not math.isfinite(number) or not low <= number <= high:
            raise ApiError("bad_request", f"{name} must be a number between {low:g} and {high:g}")
        sec[name] = number
        sent.append(name)
    options["sec"], options["sec_sent"] = sec, tuple(sent)

    migrate = text("migrate")
    if migrate is not None:
        flag = migrate.lower()
        if flag not in ("true", "false", "1", "0"):
            raise ApiError("bad_request", "migrate must be true or false")
        options["migrate"] = flag in ("true", "1")
    return ProcessingOptions(**options)


def chain_settings(options, mode, kind, warnings):
    """(steps to run, gain method, run_chain SEC arguments); appends notes to ``warnings``.

    Steps only apply in "full" mode. Gain settings apply only when "gain" runs,
    SEC settings only with gain_method "sec". Settings that do not apply are
    ignored with a warning.
    """

    if mode == "detector":
        if options.steps_sent and set(options.steps) != set(STEPS):
            warnings.append(WARN_STEPS_DETECTOR)
        if options.gain_method_sent or options.sec_sent:
            warnings.append(WARN_GAIN_DETECTOR)
        return (), "agc", {}
    steps = tuple(step for step in options.steps if not (step == "time_zero" and kind == "image"))
    method = options.gain_method or DEFAULT_GAIN[kind]
    if "gain" not in steps:
        if options.gain_method_sent or options.sec_sent:
            warnings.append(WARN_GAIN_NOT_RUN)
        return steps, "agc", {}
    if method == "agc":
        if options.sec_sent:
            warnings.append(WARN_SEC_WITH_AGC)
        return steps, "agc", {}
    return steps, "sec", {SEC_FIELDS[name][3]: value for name, value in options.sec.items()}


def processing_payload(mode, kind, info=None):
    """The response's ``processing`` object; ``info`` is run_chain's (None in detector mode)."""

    if mode == "detector" or info is None:
        skipped = [{"name": step, "reason": SKIP_DETECTOR} for step in STEPS]
        return {"steps_available": list(STEPS), "steps_run": [], "steps_skipped": skipped,
                "parameters": _parameters({})}
    skipped = []
    for step in info["steps_skipped"]:
        reason = SKIP_IMAGE_TIME_ZERO if step == "time_zero" and kind == "image" else SKIP_NOT_REQUESTED
        skipped.append({"name": step, "reason": reason})
    return {
        "steps_available": list(STEPS),
        "steps_run": list(info["steps_run"]),
        "steps_skipped": skipped,
        "parameters": _parameters(info),
    }


def _parameters(info):
    sec = info.get("sec") or {}

    def number(value):
        return None if value is None else axes._r(value)

    return {
        "dewow_ns": number(info.get("dewow_ns")),
        "band_low_hz": number(info.get("band_low_hz")),
        "band_high_hz": number(info.get("band_high_hz")),
        "gain_method": info.get("gain_method"),
        "agc_ns": number(info.get("agc_ns")),
        "sec_attenuation_db_m": number(sec.get("attenuation_db_m")),
        "sec_max_gain_db": number(sec.get("max_gain_db")),
        "sec_power": number(sec.get("power")),
    }


@dataclass
class Prepared:
    model_image: np.ndarray
    raw_image: np.ndarray | None
    n_traces: int
    n_samples: int
    metadata: dict
    warnings: list = field(default_factory=list)
    # Circle fit input (app/fit.py): the full-resolution record, before 8-bit
    # scaling. Raw records in full mode: the processed float array; detector
    # mode: the unprocessed record; images: the decoded grey image.
    fit_data: np.ndarray | None = None
    fit_kind: str = "raw"  # 09a envelope kind: "raw" or "image"
    # The unprocessed record, for the time reference, when fit_data is processed.
    fit_raw: np.ndarray | None = None
    dt_ns: float | None = None  # sample interval of fit_data; None without a time window
    # Samples the chain's time zero moved the record up (median over traces).
    time_shift_samples: float = 0.0
    fit_note: str | None = None  # warning added when circles are fitted
    processing: dict | None = None  # the response's "processing" object
    # Migration input (app/migration.py): the unprocessed record, or an image's
    # amplitude (v - 128) / 128; kind "raw" or "image"; the steps that ran and
    # the gain, so the migrated image is processed like the processed one.
    record: np.ndarray | None = None
    record_kind: str = "raw"
    steps_run: tuple = ()
    gain_method: str = "agc"
    gain_options: dict = field(default_factory=dict)


def chain_to_uint8(data, dt, frequency_hz):
    """GPRadar processing chain and robust 8-bit scaling; same shape as ``data``."""

    processed, _picks, windows = process_scene_array(np.asarray(data, dtype=np.float64), dt, frequency_hz)
    return robust_to_uint8(processed), windows


def image_chain_to_uint8(grey, dt, frequency_hz):
    """Full mode on an image: (v - 128) / 128, then the chain without time zero."""

    amplitude = (np.asarray(grey, dtype=np.float64) - 128.0) / 128.0
    windows = processing_windows(frequency_hz)
    dewowed = preprocessing.dewow(amplitude, dt, windows["dewow_ns"])
    cleaned = preprocessing.remove_background(dewowed)
    low, high = preprocessing.default_band(frequency_hz, 0.5 / dt)
    filtered = preprocessing.bandpass(cleaned, dt, low, high)
    gained = preprocessing.gain_agc(filtered, dt, windows["agc_ns"])
    return robust_to_uint8(gained)


def resize_to_model(grey):
    """8-bit record image -> 224 x 224, exactly as GPRadar 07a ``processed_image``."""

    image = Image.fromarray(grey, mode="L").resize(
        (RAW_IMAGE_SIZE, RAW_IMAGE_SIZE), resample=Image.Resampling.BILINEAR
    )
    return np.asarray(image, dtype=np.uint8)


def file_metadata(inp):
    """Metadata the file itself records."""

    if isinstance(inp, ImageInput):
        return {}
    scan = inp.scan
    out = {"time_window_ns": scan.data.shape[0] * scan.dt * 1e9}
    if scan.trace_spacing:
        out["trace_spacing_m"] = scan.trace_spacing
    if scan.frequency:
        out["frequency_mhz"] = scan.frequency / 1e6
    offset = tx_rx_offset_m(scan)
    if offset is not None:
        out["tx_rx_offset_m"] = offset
    return out


def tx_rx_offset_m(scan):
    """Transmitter-receiver distance from the recorded positions, or None.

    gprMax records both antenna positions per trace (or per file for an
    A-scan). The distance is only used when every trace has the same offset.
    It is the straight-line distance: gprMax does not say which axis is
    vertical, and the antennas sit at the same height in GPRadar's scenes,
    so this is the horizontal distance there.
    """

    tx = np.asarray(scan.source.positions, dtype=float)
    rx = np.asarray(scan.positions, dtype=float)
    if tx.shape != rx.shape or not (np.all(np.isfinite(tx)) and np.all(np.isfinite(rx))):
        return None
    offsets = np.linalg.norm(rx - tx, axis=1)
    if offsets.size == 0 or not np.allclose(offsets, offsets[0], rtol=0.0, atol=1e-6):
        return None
    return round(float(np.median(offsets)), 6)  # positions sit on a grid; drop float noise


def _check_band(frequency_hz, dt, source):
    nyquist = 0.5 / dt
    if not 0.5 * frequency_hz < nyquist:
        code = "bad_request" if source == "file" else "invalid_metadata"
        raise ApiError(
            code,
            f"centre frequency {frequency_hz / 1e6:g} MHz is too high for the sampling "
            f"(Nyquist {nyquist / 1e6:g} MHz)",
        )


def prepare(inp, mode, user_meta, max_elements, sample_meta=None, options=None):
    """Build the model image (and the raw image to show) for one input.

    ``sample_meta`` is a bundled sample's manifest metadata. Its values fill
    the gaps the file leaves (source "sample"); the file's and the user's win.
    A manifest note that says the values are assumed becomes a warning.
    ``options`` (ProcessingOptions) choose the steps and the gain in "full" mode.
    """

    warnings = list(getattr(inp, "warnings", []))
    sample_meta = sample_meta or {}
    known = {name: value for name, value in sample_meta.items() if name in axes.FIELDS and value is not None}
    metadata = axes.resolve(file_metadata(inp), user_meta, warnings, sample_values=known)
    note = sample_meta.get("note")
    if note and "assumed" in note.lower() and note not in warnings:
        warnings.append(note)
    frequency_hz = axes.value(metadata, "frequency_mhz") * 1e6
    freq_source = metadata["frequency_mhz"]["source"]
    options = options or ProcessingOptions()
    kind = "image" if isinstance(inp, ImageInput) else "raw"
    steps, gain_method, gain_options = chain_settings(options, mode, kind, warnings)
    chain = {
        "steps": steps,
        "gain_method": gain_method,
        "velocity_m_ns": axes.value(metadata, "velocity_m_ns"),  # SEC
        **gain_options,
    }
    info = None

    window_ns = axes.value(metadata, "time_window_ns")
    fit = {}
    if isinstance(inp, ImageInput):
        grey = inp.grey
        n_samples, n_traces = inp.source_shape
        fit = {
            "fit_data": grey,
            "fit_kind": "image",
            "dt_ns": window_ns / grey.shape[0] if window_ns else None,  # decoded rows
            "fit_note": fit_module.WARN_IMAGE,
            "record": grey,
            "record_kind": "image",
        }
        if mode == "detector":
            model_image, raw = grey, None
        else:
            if grey.size > max_elements:
                raise ApiError(
                    "too_large",
                    f"full mode is limited to {max_elements} pixels; use detector mode for this image",
                )
            window = axes.value(metadata, "time_window_ns") or IMAGE_DEFAULT_WINDOW_NS
            dt = window * 1e-9 / grey.shape[0]  # decoded height (a large JPEG may be reduced)
            if "bandpass" in steps:
                _check_band(frequency_hz, dt, freq_source)
            # As image_chain_to_uint8, with the chosen steps and gain.
            amplitude = (np.asarray(grey, dtype=np.float64) - 128.0) / 128.0
            processed, info = preprocessing.run_chain(amplitude, dt, frequency_hz, kind="image", **chain)
            model_image = robust_to_uint8(processed)
            raw = grey
            warnings.append(WARN_IMAGE_FULL)
    else:
        scan = inp.scan
        n_samples, n_traces = scan.data.shape
        dt_ns = window_ns / n_samples if window_ns else None
        if mode == "full":
            if "bandpass" in steps:
                _check_band(frequency_hz, scan.dt, freq_source)
            # As chain_to_uint8, with the chosen steps and gain, keeping the float
            # record and the time-zero picks for the circle fit (the 224 x 224
            # squeeze destroys the hyperbola).
            processed, info = preprocessing.run_chain(
                np.asarray(scan.data, dtype=np.float64), scan.dt, frequency_hz, kind="raw", **chain
            )
            picks = info["time_zero_picks"]
            model_image = resize_to_model(robust_to_uint8(processed))
            raw = resize_to_model(robust_to_uint8(scan.data))
            fit = {
                "fit_data": processed,
                "fit_raw": scan.data,
                "dt_ns": dt_ns,
                "time_shift_samples": float(np.median(picks)) if picks is not None else 0.0,
            }
        else:
            model_image = resize_to_model(robust_to_uint8(scan.data))
            raw = None
            warnings.append(WARN_RAW_DETECTOR)
            fit = {"fit_data": scan.data, "dt_ns": dt_ns, "fit_note": fit_module.WARN_UNPROCESSED}
        fit["record"] = scan.data

    if window_ns:
        warnings.append(WARN_DEPTH)
    return Prepared(
        model_image=np.ascontiguousarray(model_image, dtype=np.uint8),
        raw_image=raw,
        n_traces=int(n_traces),
        n_samples=int(n_samples),
        metadata=metadata,
        warnings=warnings,
        processing=processing_payload(mode, kind, info),
        steps_run=tuple(info["steps_run"]) if info else (),
        gain_method=gain_method,
        gain_options=gain_options,
        **fit,
    )


def png_base64(grey):
    """PNG for display; images wider than 2000 px are downscaled (boxes use box_norm)."""

    grey = np.ascontiguousarray(grey, dtype=np.uint8)
    height, width = grey.shape
    if width > DISPLAY_MAX_WIDTH:
        new_h = max(1, round(height * DISPLAY_MAX_WIDTH / width))
        grey = cv2.resize(grey, (DISPLAY_MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", grey)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


WARN_MIGRATION_NEEDS_AXES = "migration skipped: it needs trace spacing and time window"
WARN_MIGRATION_IMAGE_DETECTOR = "migration skipped: images are not migrated in detector mode"
WARN_MIGRATION_TOO_LARGE = "migration skipped: record too large for migration ({n} values, limit {limit})"
WARN_MIGRATION_FAILED = "migration skipped: it could not be run on this record"


def transmission_time_ns(prepared, record, dt_ns):
    """The moment of transmission on the processed record's time axis, in ns.

    The same reference fit.circles_for_boxes gives the circles: 09a's
    time_reference_ns on the unprocessed record, moved up by the chain's
    time-zero shift. Images have no direct wave: 0.
    """

    if prepared.record_kind == "image":
        return 0.0
    offset_m = axes.value(prepared.metadata, "tx_rx_offset_m")
    reference_ns = fit_module.time_reference_ns(record, dt_ns, offset_m, "raw")
    return reference_ns - prepared.time_shift_samples * dt_ns


def migrate_step(prepared, options, mode, max_elements, boxes, circles):
    """Migrate after detection: (migrated_png or None, focus per box or None, warnings).

    Runs when ``options.migrate`` is true, or by default when trace spacing and
    time window are known. A requested migration that cannot run is skipped
    with a warning, never an error; so is a record over ``max_elements``
    (MIGRATE_MAX_ELEMENTS: Stolt's padded FFT is the largest array of a run).
    Foci are only looked for under boxes that have a circle, and their depths
    are measured from the same transmission time as the circles.
    """

    metadata = prepared.metadata
    spacing_m = axes.value(metadata, "trace_spacing_m")
    window_ns = axes.value(metadata, "time_window_ns")
    requested = options.migrate if options.migrate is not None else bool(spacing_m and window_ns)
    foci = [None] * len(boxes)
    if not requested:
        return None, foci, []
    record = prepared.record
    if not spacing_m or not window_ns:
        return None, foci, [WARN_MIGRATION_NEEDS_AXES]
    if prepared.record_kind == "image" and mode == "detector":
        return None, foci, [WARN_MIGRATION_IMAGE_DETECTOR]
    if record is None:
        return None, foci, [WARN_MIGRATION_FAILED]
    if record.size > max_elements:
        return None, foci, [WARN_MIGRATION_TOO_LARGE.format(n=record.size, limit=max_elements)]

    if prepared.record_kind == "image":
        record = (np.asarray(record, dtype=np.float64) - 128.0) / 128.0
    n_rows, n_columns = record.shape
    # A large JPEG may be decoded at reduced size: one column spans several traces.
    column_spacing_m = spacing_m * prepared.n_traces / n_columns
    with_circle = [index for index, circle in enumerate(circles) if circle is not None]
    try:
        time_reference_ns = transmission_time_ns(prepared, record, window_ns / n_rows)
        migrated, found = migration.migrate_for_run(
            np.asarray(record, dtype=np.float64),
            prepared.record_kind,
            window_ns / n_rows,
            column_spacing_m,
            axes.value(metadata, "velocity_m_ns"),
            axes.value(metadata, "frequency_mhz"),
            prepared.steps_run,
            prepared.gain_method,
            prepared.gain_options,
            [boxes[index] for index in with_circle],
            prepared.model_image.shape,
            time_reference_ns=time_reference_ns,
        )
    except ValueError:
        return None, foci, [WARN_MIGRATION_FAILED]
    for index, focus in zip(with_circle, found):
        foci[index] = focus
    # Same 8-bit scaling and size rule as processed_png.
    grey = robust_to_uint8(migrated)
    if prepared.record_kind == "raw":
        grey = resize_to_model(grey)
    return png_base64(grey), foci, [migration.WARN_MIGRATION]


def detections_payload(boxes, scores, prepared, circles=None):
    height, width = prepared.model_image.shape
    circles = circles if circles is not None else [None] * len(boxes)
    out = []
    for index, (box, score) in enumerate(zip(boxes, scores), start=1):
        x0, y0, x1, y1 = (float(v) for v in box)
        out.append(
            {
                "id": index,
                "confidence": round(float(score), 4),
                "box_px": {"x_min": round(x0, 2), "y_min": round(y0, 2), "x_max": round(x1, 2), "y_max": round(y1, 2)},
                "box_norm": {
                    "x_min": round(x0 / width, 5),
                    "y_min": round(y0 / height, 5),
                    "x_max": round(x1 / width, 5),
                    "y_max": round(y1 / height, 5),
                },
                "apex": axes.apex(
                    (x0, y0, x1, y1), width, height, prepared.n_traces, prepared.n_samples, prepared.metadata
                ),
                "circle": circles[index - 1],
            }
        )
    return out


def size_class(n_values):
    """Coarse size label for logs (never the exact size or name)."""

    if n_values <= 250_000:
        return "small"
    if n_values <= 1_000_000:
        return "medium"
    return "large"


def is_default_setup(options, mode, user_meta, default_mode):
    """True when a sample run asks for nothing but the sample's defaults.

    Default: no mode or the sample's default mode, no user metadata, every
    step (unsent or all five), no gain_method (or "sec"), no SEC field and no
    migrate field. Such a run gives the sample's stored result
    (results/<id>.json). An explicit gain_method "sec" counts only in "full"
    mode: in "detector" mode any gain setting adds a warning, so the response
    would differ. This assumes, as for every bundled sample, that the samples
    with default mode "full" are raw records (whose default gain is SEC).
    """

    if mode not in (None, default_mode) or user_meta or options.sec_sent or options.migrate is not None:
        return False
    if options.steps_sent and options.steps != STEPS:
        return False
    if options.gain_method_sent and (options.gain_method != DEFAULT_GAIN["raw"] or default_mode == "detector"):
        return False
    return True


def stored_result_path(samples_dir, sample_id):
    """Where a sample's stored result lives (written by scripts/store_sample_results.py)."""

    return Path(samples_dir) / RESULTS_DIRNAME / f"{sample_id}.json"


def run_sample_default(entry, settings, model, run_id):
    """The /run result of a sample's default request: what its stored result holds.

    Same call as POST /run with only sample_id; returns run_job's dict
    (including ``_size_class``).
    """

    return run_job(
        Path(settings.samples_dir) / entry["file"], settings, model, None, {}, entry["file"], run_id,
        default_mode=entry["default_mode"], allow_npz=True, sample_meta=entry.get("metadata"),
        options=ProcessingOptions(),
    )


def run_job(
    path, settings, model, mode, user_meta, filename, run_id, default_mode=None, allow_npz=False, sample_meta=None,
    options=None,
):
    """Read, prepare, detect and build the 200 response for one input file."""

    start = time.perf_counter()
    inp, kind = read_path(path, settings, allow_npz=allow_npz)
    t_read = time.perf_counter()

    mode = mode or default_mode or ("detector" if kind == "image" else "full")
    options = options or ProcessingOptions()
    prepared = prepare(inp, mode, user_meta, settings.max_array_elements, sample_meta, options)
    del inp
    t_prep = time.perf_counter()

    boxes, scores, n_windows, cut_at = detect_tiled(
        model.session, prepared.model_image, min_conf=settings.min_conf, max_windows=settings.max_windows
    )
    t_inf = time.perf_counter()
    circles, fit_warnings = fit_module.circles_for_boxes(prepared, boxes, scores)
    prepared.fit_data = prepared.fit_raw = None  # free the full-resolution records
    t_fit = time.perf_counter()
    migrated_png, foci, migrate_warnings = migrate_step(
        prepared, options, mode, settings.migrate_max_elements, boxes, circles
    )
    prepared.record = None
    for circle, focus in zip(circles, foci):
        if circle is not None:
            circle["migrated_focus"] = focus
    t_migrate = time.perf_counter()
    height, width = prepared.model_image.shape
    if n_windows > 1:
        prepared.warnings.append(f"Long profile: detected in {n_windows} overlapping windows and merged.")
    if cut_at is not None:
        prepared.warnings.append(
            f"Profile cut: only the first {cut_at} of {width} px were analysed "
            f"(limit {settings.max_windows} windows)."
        )
    prepared.warnings.extend(fit_warnings)
    prepared.warnings.extend(migrate_warnings)

    images = {"processed_png": png_base64(prepared.model_image), "migrated_png": migrated_png}
    if prepared.raw_image is not None:
        images = {"raw_png": png_base64(prepared.raw_image), **images}

    result = {
        "run_id": run_id,
        "api_version": API_VERSION,
        "mode": mode,
        "model": {"repo": model.repo, "revision": model.revision},
        "input": {
            "kind": kind,
            "filename": filename,
            "width_px": int(width),
            "height_px": int(height),
            "n_traces": prepared.n_traces,
            "n_samples": prepared.n_samples,
        },
        "metadata": prepared.metadata,
        "images": images,
        "axes": axes.build_axes(prepared.metadata, prepared.n_traces, prepared.n_samples),
        "detections": detections_payload(boxes, scores, prepared, circles),
        "warnings": prepared.warnings,
        "processing": prepared.processing,
    }
    end = time.perf_counter()
    result["timings_ms"] = {
        "read": round(1000 * (t_read - start), 1),
        "preprocess": round(1000 * (t_prep - t_read), 1),
        "inference": round(1000 * (t_inf - t_prep), 1),
        "fit": round(1000 * (t_fit - t_inf), 1),
        "migrate": round(1000 * (t_migrate - t_fit), 1),
        "total": round(1000 * (end - start), 1),
    }
    result["_size_class"] = size_class(prepared.n_traces * prepared.n_samples)
    return result
