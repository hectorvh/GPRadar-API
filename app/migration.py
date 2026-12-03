"""Migration for /run: GPRadar 09c (Stolt), vendored, and the step that runs it.

Migration collapses each hyperbola to a spot at its target, so it is a visual
check of the velocity used for the circles. It runs after detection on the
full-resolution record and never changes the detections: the detector is
trained on hyperbolas, so migrated data is never fed to it.
"""

from __future__ import annotations

import importlib
import math
import sys

import numpy as np
from scipy.signal import hilbert

from .gpr import preprocessing

# 09c's migrate_record imports GPRadar's 02b by module name. 02b is vendored
# here as app/gpr/preprocessing, so the name points at that copy and the
# vendored block below stays unchanged (app/fit.py sets the same alias).
sys.modules.setdefault("02b_preprocessing", preprocessing)

# ---- Vendored from hectorvh/GPRadar src/09c_migration.py at v2.0.0 (aa0fe4c)
# ---- (all functions; unchanged. Left out: the module docstring and the
# ---- ROOT / sys.path set-up.)
# Licence: AGPL-3.0 (same as GPRadar). Do not edit here; change GPRadar and re-vendor.

def _next_pow2(value):
    return 1 << int(np.ceil(np.log2(max(int(value), 1))))


def _cosine_ramp(n, fraction):
    """Ramp from 0 to 1 over ``fraction`` of n samples (half a cosine)."""

    width = int(round(float(fraction) * n))
    if width < 1:
        return np.ones(0)
    return 0.5 - 0.5 * np.cos(np.pi * (np.arange(width) + 0.5) / width)


def stolt_migrate(
    data, dt_ns, trace_spacing_m, velocity_m_ns, pad_traces=None, pad_samples=None, taper=0.1
):
    """F-K (Stolt) migration of a zero-offset section at one velocity.

    Exploding reflector: the section is the wavefield of sources on the
    reflectors firing at t = 0 and travelling at v / 2, so the two-way
    hyperbola becomes a one-way problem at half the velocity.

    Steps: cosine taper over ``taper`` of the traces at both ends and of the
    samples at the bottom (the top is the real start of the record, and is
    left alone); zero-pad in time and space (default: the next power of two
    of twice each size) so the FFT does not wrap events around; 2D FFT to
    (omega, kx); zero the evanescent region |kx| > |omega| / (v / 2); map each
    output vertical frequency to omega = sign(kz) * (v / 2) * sqrt(kx**2 + kz**2)
    by linear interpolation along omega; scale by the Jacobian; inverse FFT.

    The Jacobian (v / 2)**2 * kz / omega is applied on the output time axis,
    where kz = omega_out / (v / 2), so it reads omega_out / omega; the
    remaining v / 2 is the change of variable from kz to omega_out. It is set
    to 0 where omega = 0 (only at kx = kz = 0, the mean).

    Returns the migrated section on the input time axis (output time = 2 z / v),
    cropped to the input size.
    """

    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("data must have shape (samples, traces)")
    dt_ns, dx, v = float(dt_ns), float(trace_spacing_m), float(velocity_m_ns)
    if dt_ns <= 0 or dx <= 0 or v <= 0:
        raise ValueError("dt_ns, trace_spacing_m and velocity_m_ns must be positive")
    if not 0 <= taper < 0.5:
        raise ValueError("taper must be in [0, 0.5)")
    n_samples, n_traces = values.shape
    nt = int(pad_samples) if pad_samples else _next_pow2(2 * n_samples)
    nx = int(pad_traces) if pad_traces else _next_pow2(2 * n_traces)
    if nt < n_samples or nx < n_traces:
        raise ValueError("padding must not be smaller than the data")

    tapered = values.copy()
    ramp = _cosine_ramp(n_traces, taper)
    if ramp.size:
        tapered[:, : ramp.size] *= ramp
        tapered[:, n_traces - ramp.size :] *= ramp[::-1]
    ramp = _cosine_ramp(n_samples, taper)
    if ramp.size:
        tapered[n_samples - ramp.size :, :] *= ramp[::-1, np.newaxis]

    padded = np.zeros((nt, nx))
    padded[:n_samples, :n_traces] = tapered
    spectrum = np.fft.fft2(padded)
    omega = 2.0 * np.pi * np.fft.fftfreq(nt, d=dt_ns)  # rad/ns
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)  # rad/m
    v_half = 0.5 * v

    # Evanescent energy cannot come from a real reflector.
    spectrum[np.abs(kx)[np.newaxis, :] * v_half > np.abs(omega)[:, np.newaxis]] = 0.0

    order = np.argsort(omega)
    omega_sorted = omega[order]
    migrated = np.zeros_like(spectrum)
    omega_out = omega  # output vertical frequency, = (v / 2) kz
    for column in range(nx):
        target = np.sign(omega_out) * np.sqrt(omega_out**2 + (v_half * kx[column]) ** 2)
        trace = spectrum[order, column]
        real = np.interp(target, omega_sorted, trace.real, left=0.0, right=0.0)
        imag = np.interp(target, omega_sorted, trace.imag, left=0.0, right=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            jacobian = np.where(target != 0.0, omega_out / target, 0.0)
        migrated[:, column] = (real + 1j * imag) * jacobian
    image = np.fft.ifft2(migrated).real
    return image[:n_samples, :n_traces]


def kirchhoff_migrate(data, dt_ns, trace_spacing_m, velocity_m_ns, aperture_m=None):
    """Diffraction summation: a slow reference to cross-check Stolt.

    Each output point (x, t0) sums the input along the hyperbola
    t = sqrt(t0**2 + (2 (x' - x) / v)**2) over traces within ``aperture_m``,
    weighted by the obliquity t0 / t and interpolated linearly in time. No
    wavelet-shaping filter, so amplitudes are only roughly comparable with
    Stolt; focus positions are. Only for tests and small records.
    """

    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("data must have shape (samples, traces)")
    dt_ns, dx, v = float(dt_ns), float(trace_spacing_m), float(velocity_m_ns)
    n_samples, n_traces = values.shape
    t0 = np.arange(n_samples) * dt_ns
    x = np.arange(n_traces) * dx
    aperture = np.inf if aperture_m is None else float(aperture_m)
    out = np.zeros_like(values)
    for out_trace in range(n_traces):
        for in_trace in range(n_traces):
            distance = x[in_trace] - x[out_trace]
            if abs(distance) > aperture:
                continue
            t = np.sqrt(t0**2 + (2.0 * distance / v) ** 2)
            sample = t / dt_ns
            inside = sample <= n_samples - 1
            low = np.floor(sample[inside]).astype(int)
            high = np.minimum(low + 1, n_samples - 1)
            frac = sample[inside] - low
            column = values[:, in_trace]
            picked = (1.0 - frac) * column[low] + frac * column[high]
            with np.errstate(divide="ignore", invalid="ignore"):
                weight = np.where(t[inside] > 0, t0[inside] / t[inside], 1.0)
            out[inside, out_trace] += weight * picked
    return out


def time_to_depth_axis(n_samples, dt_ns, velocity_m_ns):
    """Depth in metres of each sample of a migrated section: z = v t / 2."""

    return 0.5 * float(velocity_m_ns) * np.arange(int(n_samples)) * float(dt_ns)


def migrate_record(
    raw_or_processed,
    dt_ns,
    trace_spacing_m,
    velocity_m_ns,
    frequency_mhz,
    steps=("time_zero", "dewow", "background", "bandpass", "gain"),
    kind="raw",
    gain_method="agc",
    **gain_options,
):
    """Process, migrate, then gain: returns (migrated, depth_m).

    The enabled steps up to and including band-pass run first (02b
    ``run_chain``), then Stolt migration, then the chosen gain (AGC or SEC,
    with the chain's parameters) if "gain" is in ``steps``. Gain comes last
    because AGC would otherwise reshape the hyperbola's amplitudes before
    they are summed. Depth is measured from the record's time zero.
    """

    processing = importlib.import_module("02b_preprocessing")
    dt_s = float(dt_ns) * 1e-9
    frequency_hz = float(frequency_mhz) * 1e6
    before_gain = tuple(step for step in steps if step != "gain")
    processed, _info = processing.run_chain(
        raw_or_processed, dt_s, frequency_hz, steps=before_gain, kind=kind
    )
    migrated = stolt_migrate(processed, dt_ns, trace_spacing_m, velocity_m_ns)
    if "gain" in steps:
        # SEC needs a velocity; the migration velocity unless told otherwise.
        options = dict(gain_options)
        gain_velocity = options.pop("gain_velocity_m_ns", velocity_m_ns)
        migrated, _gain_info = processing.run_chain(
            migrated, dt_s, frequency_hz, steps=("gain",), kind="image",
            gain_method=gain_method, velocity_m_ns=gain_velocity, **options,
        )
    return migrated, time_to_depth_axis(migrated.shape[0], dt_ns, velocity_m_ns)


def focus_points(migrated, dt_ns, trace_spacing_m, velocity_m_ns, boxes):
    """Where each box's energy ended up after migration.

    ``boxes`` are (x_min, y_min, x_max, y_max) in trace and sample indices of
    the section before migration. Migration keeps the apex time and pulls the
    flanks into it, so the same x range and the box's own time range (top to
    bottom) hold the focus. Returns one dict per box: x_m (from the first
    trace), depth_m = v t / 2, time_ns and the envelope amplitude at the
    maximum, refined in time with a 3-point parabola.
    """

    envelope = np.abs(hilbert(np.asarray(migrated, dtype=np.float64), axis=0))
    n_samples, n_traces = envelope.shape
    out = []
    for box in boxes:
        x_min, y_min, x_max, y_max = (float(v) for v in box)
        first = max(int(np.ceil(x_min - 0.5)), 0)
        last = min(int(np.floor(x_max - 0.5)), n_traces - 1)
        top = max(int(np.ceil(y_min)), 0)
        bottom = min(int(np.floor(y_max)), n_samples - 1)
        if last < first or bottom < top:
            out.append({"x_m": np.nan, "depth_m": np.nan, "time_ns": np.nan, "amplitude": np.nan})
            continue
        region = envelope[top : bottom + 1, first : last + 1]
        row, col = np.unravel_index(int(np.argmax(region)), region.shape)
        sample, trace = top + row, first + col
        shift = 0.0
        if 0 < sample < n_samples - 1:
            a, b, c = envelope[sample - 1 : sample + 2, trace]
            curvature = a - 2.0 * b + c
            if curvature < 0:
                shift = float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))
        time_ns = (sample + shift) * float(dt_ns)
        out.append(
            {
                "x_m": trace * float(trace_spacing_m),
                "depth_m": 0.5 * float(velocity_m_ns) * time_ns,
                "time_ns": time_ns,
                "amplitude": float(envelope[sample, trace]),
            }
        )
    return out


# ---- end of vendored block


# ---- Migration for /run (GPRadar-API)

WARN_MIGRATION = "Migration assumes one constant velocity and zero Tx-Rx offset."


def migrate_for_run(
    record, kind, dt_ns, trace_spacing_m, velocity_m_ns, frequency_mhz, steps, gain_method, gain_options,
    boxes_px, model_shape, time_reference_ns=0.0,
):
    """Migrate one record and find each box's focus.

    ``record`` is the unprocessed full-resolution record (samples x traces) or,
    for an image, its amplitude (v - 128) / 128. ``steps`` are the chain steps
    that ran on the processed image. As in migrate_record: those steps up to
    band-pass, Stolt migration, then the same gain if "gain" is among them.
    The two halves are called separately so the foci are found before the
    gain: AGC flattens the envelope, which would put each box's maximum
    anywhere in the box.

    ``boxes_px`` are in model-image pixels (``model_shape`` = height, width);
    each is scaled to trace and sample indices of the record, as for the
    circles. A box with no index range gets None.

    ``time_reference_ns`` is the moment of transmission on the migrated
    record's time axis, the same reference the circle fit uses. focus_points
    measures depth from the record's time zero (the direct wave's first
    break, before the pulse peak), so each focus depth is moved to that
    reference: depth = v * (time_ns - time_reference_ns) / 2. Then a focus
    and a circle top over the same target compare directly.

    Returns (migrated image data, foci) with foci one {"x_m", "depth_m"} dict
    or None per box.
    """

    before_gain = tuple(step for step in steps if step != "gain")
    migrated, _depth_m = migrate_record(
        record, dt_ns, trace_spacing_m, velocity_m_ns, frequency_mhz, steps=before_gain, kind=kind
    )
    n_samples, n_traces = migrated.shape
    model_h, model_w = model_shape
    index_boxes = [
        (
            min(max(float(x0) / model_w * n_traces, 0.0), n_traces),
            min(max(float(y0) / model_h * n_samples, 0.0), n_samples),
            min(max(float(x1) / model_w * n_traces, 0.0), n_traces),
            min(max(float(y1) / model_h * n_samples, 0.0), n_samples),
        )
        for x0, y0, x1, y1 in boxes_px
    ]
    foci = []
    for point in focus_points(migrated, dt_ns, trace_spacing_m, velocity_m_ns, index_boxes):
        if math.isfinite(point["x_m"]) and math.isfinite(point["time_ns"]):
            depth_m = 0.5 * float(velocity_m_ns) * (float(point["time_ns"]) - float(time_reference_ns))
            foci.append({"x_m": round(float(point["x_m"]), 4), "depth_m": round(depth_m, 4)})
        else:
            foci.append(None)
    if "gain" in steps:
        # migrate_record's last step: the chain's gain, SEC at the migration velocity.
        migrated, _info = preprocessing.run_chain(
            migrated, float(dt_ns) * 1e-9, float(frequency_mhz) * 1e6, steps=("gain",), kind="image",
            gain_method=gain_method, velocity_m_ns=velocity_m_ns, **gain_options,
        )
    return migrated, foci
