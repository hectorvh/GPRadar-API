"""Pydantic models mirroring the API contract (section 1.3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelInfo(Strict):
    repo: str
    file: str
    revision: str
    sha256: str


class Health(Strict):
    status: Literal["ok"]
    api_version: str
    model: ModelInfo


class SampleMetadata(Strict):
    """What is known about a bundled sample; /run uses these as the file's values."""

    frequency_mhz: float | None = None
    time_window_ns: float | None = None
    trace_spacing_m: float | None = None
    velocity_m_ns: float | None = None
    eps_r: float | None = None
    tx_rx_offset_m: float | None = None
    note: str


class Sample(Strict):
    id: str
    name: str
    # image: a B-scan picture; gprmax: a gprMax simulation; field (2.1.0): a real
    # raw radar record. /run reports both record kinds as input.kind "gprmax".
    kind: Literal["image", "gprmax", "field"]
    default_mode: Literal["full", "detector"]
    citation: str
    description: str
    metadata: SampleMetadata | None = None
    # 2.1.0. featured: listed by plain GET /samples (the 2.0 list); the others
    # only with ?include=catalog. source: where the file came from.
    featured: bool = False
    licence: str
    source: str
    # True when GET /samples/{id}/result can answer: a stored result made with
    # this API version and the loaded model. Set by the server, not the manifest.
    has_stored_result: bool = False


class RunModel(Strict):
    repo: str
    revision: str


class RunInput(Strict):
    kind: Literal["image", "gprmax"]
    filename: str
    width_px: int
    height_px: int
    n_traces: int
    n_samples: int


class MetaField(Strict):
    value: float | None
    # user: sent with the request; file: read from the file itself; sample: from
    # the bundled sample's manifest (may be assumed, see GET /samples); default.
    source: Literal["user", "file", "sample", "default"]


class Metadata(Strict):
    frequency_mhz: MetaField
    time_window_ns: MetaField
    trace_spacing_m: MetaField
    velocity_m_ns: MetaField
    eps_r: MetaField
    tx_rx_offset_m: MetaField


class Images(Strict):
    raw_png: str | None = None
    processed_png: str
    migrated_png: str | None = None  # 2.0.0; null when migration did not run


class AxisX(Strict):
    unit: Literal["m", "trace"]
    min: float
    max: float


class AxisY(Strict):
    unit: Literal["ns", "sample"]
    min: float
    max: float


class AxisDepth(Strict):
    unit: Literal["m"]
    min: float
    max: float
    velocity_m_ns: float


class Axes(Strict):
    x: AxisX
    y: AxisY
    depth: AxisDepth | None


class Box(Strict):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class Apex(Strict):
    trace: float
    sample: float
    distance_m: float | None = None
    twt_ns: float | None = None
    depth_m: float | None = None


class MigratedFocus(Strict):
    """Where the box's energy focused after migration (GPRadar 09c focus_points)."""

    x_m: float
    depth_m: float


class Circle(Strict):
    """Buried circle fitted to the hyperbola (GPRadar 09a); None where a value is NaN."""

    x_m: float | None
    top_depth_m: float | None
    centre_depth_m: float | None
    radius_m: float | None
    x_std_m: float | None
    centre_depth_std_m: float | None
    radius_std_m: float | None
    rms_ns: float | None
    n_picks: int
    velocity_m_ns: float | None
    fitted_velocity_m_ns: float | None
    status: Literal["ok", "poor_fit", "radius_unresolved", "too_few_picks"]
    reason: str | None = None  # which rule set the status, in a few words; None when "ok"
    migrated_focus: MigratedFocus | None = None  # 2.0.0; null when migration did not run


class Detection(Strict):
    id: int
    confidence: float = Field(ge=0, le=1)
    box_px: Box
    box_norm: Box
    apex: Apex
    circle: Circle | None = None  # 2.0.0


class Timings(Strict):
    read: float
    preprocess: float
    inference: float
    fit: float = 0.0  # 2.0.0
    migrate: float = 0.0  # 2.0.0
    total: float


Step = Literal["time_zero", "dewow", "background", "bandpass", "gain"]


class ProcessingSkip(Strict):
    name: Step
    reason: str


class ProcessingParameters(Strict):
    """Settings of the steps that ran; None for a step (or gain method) that did not."""

    dewow_ns: float | None
    band_low_hz: float | None
    band_high_hz: float | None
    gain_method: Literal["agc", "sec"] | None
    agc_ns: float | None
    sec_attenuation_db_m: float | None
    sec_max_gain_db: float | None
    sec_power: float | None


class Processing(Strict):
    steps_available: list[Step]
    steps_run: list[Step]
    steps_skipped: list[ProcessingSkip]
    parameters: ProcessingParameters


class RunResponse(Strict):
    run_id: str
    api_version: str
    mode: Literal["full", "detector"]
    model: RunModel
    input: RunInput
    metadata: Metadata
    images: Images
    axes: Axes
    detections: list[Detection]
    warnings: list[str]
    timings_ms: Timings
    processing: Processing | None = None  # 2.0.0
    # 2.1.0: true when this is a bundled sample's stored result (default setup),
    # not a fresh computation. Its timings_ms are those of the stored run.
    stored: bool = False


class ErrorBody(Strict):
    code: Literal[
        "bad_request",
        "not_found",
        "method_not_allowed",
        "too_large",
        "unsupported_type",
        "invalid_metadata",
        "not_ready",
        "rate_limited",
        "internal_error",
        "busy",
        "timeout",
    ]
    message: str


class ErrorResponse(Strict):
    error: ErrorBody
