# Vendored from hectorvh/GPRadar src/02b_preprocessing.py at v2.0.0 (aa0fe4c).
# Licence: AGPL-3.0 (same as GPRadar). Do not edit here; change GPRadar and re-vendor.

"""First processing steps for a GPR B-scan.

Each function takes a copy of a ``(n_samples, n_traces)`` array and returns a
new array. Inputs are left unchanged. Sample interval ``dt`` is in seconds.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

# Quiet samples would otherwise be divided by a vanishing RMS.
_AGC_EPSILON = 1e-8
# Chain windows: three periods of the centre frequency (01c PROCESSING_PERIODS).
_CHAIN_PERIODS = 3.0
# Steps of the processing chain, in the order they always run.
CHAIN_STEPS = ("time_zero", "dewow", "background", "bandpass", "gain")
# Nepers per decibel of amplitude: 20 / ln(10).
_DB_PER_NEPER = 8.686


def time_zero(data, dt, method="threshold", threshold=0.05):
    """Align each trace so its first break sits at sample zero.

    The direct air wave and ground wave are the time reference for the record.
    Picking that arrival on every trace and shifting it to the start puts
    two-way time on a common origin, so later reflections can be compared.

    ``method="threshold"`` takes the first sample whose absolute amplitude
    reaches ``threshold`` times that trace's peak. ``method="peak"`` takes the
    first local maximum of the absolute amplitude that also reaches that
    level. Traces are shifted up and the vacated samples at the end are zero.
    ``dt`` is the sample interval in seconds; the shift itself is in samples.

    Returns the shifted array and the picked sample index of each trace.
    """

    array = _scan(data)
    _require_dt(dt)
    if method not in ("threshold", "peak"):
        raise ValueError("method must be 'threshold' or 'peak'")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    picks = np.empty(array.shape[1], dtype=int)
    magnitude = np.abs(array)
    for index in range(array.shape[1]):
        picks[index] = _first_break(magnitude[:, index], method, float(threshold))

    shifted = np.zeros(array.shape, dtype=np.float64)
    n_samples = array.shape[0]
    for index, pick in enumerate(picks):
        shifted[: n_samples - pick, index] = array[pick:, index]
    return _like(data, shifted), picks


def dewow(data, dt, window_ns):
    """Remove the low-frequency wow from each trace.

    Coupling between the antennas, and induction in the ground, add a slowly
    varying bias to a trace. Subtracting a running mean along time removes
    that bias. A window longer than the pulse leaves the reflection in place.

    ``window_ns`` is the averaging length in nanoseconds. It is converted to
    samples with ``dt`` (seconds).
    """

    array = _scan(data)
    _require_dt(dt)
    if not np.isfinite(window_ns) or window_ns <= 0:
        raise ValueError("window_ns must be positive")
    window = max(int(round(window_ns * 1e-9 / dt)), 1)
    values = np.asarray(array, dtype=np.float64)
    trend = uniform_filter1d(values, size=window, axis=0, mode="nearest")
    return _like(data, values - trend)


def remove_background(data, window_traces=None):
    """Remove energy that is constant along the profile.

    The direct wave and system ringing arrive at nearly the same time on every
    trace, so they form a horizontal band. Subtracting the mean trace removes
    that band. A target such as a pipe changes from trace to trace and remains.
    With ``window_traces``, the mean is taken over that many neighbouring
    traces instead of the whole profile, which keeps a slowly dipping event.
    """

    array = _scan(data)
    values = np.asarray(array, dtype=np.float64)
    if window_traces is None:
        background = values.mean(axis=1, keepdims=True)
    else:
        if not np.isfinite(window_traces) or window_traces < 1:
            raise ValueError("window_traces must be at least 1")
        background = uniform_filter1d(
            values, size=int(window_traces), axis=1, mode="nearest"
        )
    return _like(data, values - background)


def default_band(center_hz, nyquist_hz):
    """Return a pass band from half to twice the centre frequency.

    A GPR pulse is concentrated around the antenna frequency, so that octave
    each side keeps the reflection and rejects the rest. The upper edge is
    held just below Nyquist, where a digital filter has to stop.
    """

    if not np.isfinite(center_hz) or center_hz <= 0:
        raise ValueError("center_hz must be positive")
    if not np.isfinite(nyquist_hz) or nyquist_hz <= 0:
        raise ValueError("nyquist_hz must be positive")
    low = 0.5 * float(center_hz)
    high = min(2.0 * float(center_hz), float(nyquist_hz) * (1.0 - 1e-6))
    if not 0 < low < high < nyquist_hz:
        raise ValueError("centre frequency does not leave a band below Nyquist")
    return low, high


def bandpass(data, dt, low_hz, high_hz, order=4):
    """Keep the antenna band and reject the rest, without moving the pulse.

    Energy well below the antenna frequency is leftover wow and drift; energy
    well above it is noise. A zero-phase Butterworth applies the same filter
    forwards and backwards, so the reflection stays at its arrival time.
    """

    array = _scan(data)
    _require_dt(dt)
    nyquist = 0.5 / float(dt)
    if int(order) != order or order < 1:
        raise ValueError("order must be a positive integer")
    if not (
        np.isfinite(low_hz)
        and np.isfinite(high_hz)
        and 0 < low_hz < high_hz < nyquist
    ):
        raise ValueError("require 0 < low_hz < high_hz < Nyquist")
    sos = butter(
        int(order),
        [low_hz, high_hz],
        btype="bandpass",
        fs=1.0 / float(dt),
        output="sos",
    )
    values = np.asarray(array, dtype=np.float64)
    filtered = sosfiltfilt(sos, values, axis=0)
    return _like(data, filtered)


def gain_tpow(data, dt, power=1.0):
    """Boost later samples in proportion to a power of travel time.

    Spreading and attenuation make a deep reflection weaker than a shallow
    one. Multiplying by t**power, with t in nanoseconds, gives those later
    samples more weight. The first sample is at t = 0; for a positive power
    its gain is 0, so the factor stays finite.
    """

    array = _scan(data)
    _require_dt(dt)
    if not np.isfinite(power) or power < 0:
        raise ValueError("power must be non-negative")
    t_ns = np.arange(array.shape[0], dtype=np.float64) * float(dt) * 1e9
    gain = np.zeros_like(t_ns)
    if power == 0:
        gain[:] = 1.0
    else:
        np.power(t_ns, power, where=t_ns > 0, out=gain)
    values = np.asarray(array, dtype=np.float64) * gain[:, np.newaxis]
    return _like(data, values)


def gain_sec(
    data,
    dt,
    velocity_m_ns,
    attenuation_db_m=2.0,
    power=1.0,
    max_gain_db=60.0,
    t_ref_ns=None,
    frequency_hz=None,
):
    """Spreading and exponential compensation: one gain curve for every trace.

    The gain undoes geometric spreading, (t / t_ref)**power, and absorption
    along the two-way path, exp(alpha * v * t) with alpha = attenuation_db_m /
    8.686 in nepers per metre:

        g(t) = min((t / t_ref)**power * exp(alpha * v * t), 10**(max_gain_db / 20))

    with t in ns and v in m/ns. Below t_ref, g = 1, so the direct wave and the
    first samples are not boosted from zero. Unlike AGC, every trace gets the
    same curve, so relative amplitudes between traces are kept.

    ``t_ref_ns`` defaults to one centre period, which needs ``frequency_hz``.
    ``attenuation_db_m_from_soil`` gives a starting value for the attenuation.
    gain_tpow is not reused: it starts at t = 0 with no reference time or
    floor at 1.
    """

    array = _scan(data)
    _require_dt(dt)
    curve = sec_curve(
        array.shape[0], dt, velocity_m_ns, attenuation_db_m, power, max_gain_db, t_ref_ns, frequency_hz
    )
    values = np.asarray(array, dtype=np.float64) * curve[:, np.newaxis]
    return _like(data, values)


def sec_curve(
    n_samples,
    dt,
    velocity_m_ns,
    attenuation_db_m=2.0,
    power=1.0,
    max_gain_db=60.0,
    t_ref_ns=None,
    frequency_hz=None,
):
    """The gain_sec curve, one value per sample."""

    _require_dt(dt)
    if not np.isfinite(velocity_m_ns) or velocity_m_ns <= 0:
        raise ValueError("velocity_m_ns must be positive")
    if not np.isfinite(attenuation_db_m) or attenuation_db_m < 0:
        raise ValueError("attenuation_db_m must be non-negative")
    if not np.isfinite(power) or power < 0:
        raise ValueError("power must be non-negative")
    if not np.isfinite(max_gain_db) or max_gain_db < 0:
        raise ValueError("max_gain_db must be non-negative")
    if t_ref_ns is None:
        if frequency_hz is None:
            raise ValueError("give t_ref_ns, or frequency_hz for a one-period default")
        if not np.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("frequency_hz must be positive")
        t_ref_ns = 1e9 / float(frequency_hz)
    if not np.isfinite(t_ref_ns) or t_ref_ns <= 0:
        raise ValueError("t_ref_ns must be positive")
    t_ns = np.arange(int(n_samples), dtype=np.float64) * float(dt) * 1e9
    alpha_np_m = float(attenuation_db_m) / _DB_PER_NEPER
    curve = (t_ns / float(t_ref_ns)) ** float(power) * np.exp(alpha_np_m * float(velocity_m_ns) * t_ns)
    curve = np.minimum(curve, 10.0 ** (float(max_gain_db) / 20.0))
    curve[t_ns < float(t_ref_ns)] = 1.0
    return curve


def attenuation_db_m_from_soil(sigma_ms_m, eps_r):
    """Low-loss attenuation in dB/m: 1.69 * sigma / sqrt(eps_r), sigma in mS/m.

    The way to pick ``attenuation_db_m`` for gain_sec when the soil
    conductivity and permittivity are known or estimated. It holds while the
    loss tangent is small; in clay or saline ground the true loss is higher.
    """

    if not np.isfinite(sigma_ms_m) or sigma_ms_m < 0:
        raise ValueError("sigma_ms_m must be non-negative")
    if not np.isfinite(eps_r) or eps_r < 1:
        raise ValueError("eps_r must be at least 1")
    return 1.69 * float(sigma_ms_m) / float(np.sqrt(eps_r))


def gain_agc(data, dt, window_ns):
    """Flatten each trace by its running RMS so late reflections stay visible.

    A reflection's amplitude falls with depth even when the target is the
    same. Dividing by the RMS inside a short time window evens that envelope.
    A small epsilon keeps a quiet sample from being divided by zero.
    """

    array = _scan(data)
    _require_dt(dt)
    if not np.isfinite(window_ns) or window_ns <= 0:
        raise ValueError("window_ns must be positive")
    window = max(int(round(window_ns * 1e-9 / float(dt))), 1)
    values = np.asarray(array, dtype=np.float64)
    rms = np.sqrt(uniform_filter1d(values**2, size=window, axis=0, mode="nearest"))
    return _like(data, values / (rms + _AGC_EPSILON))


def run_chain(
    data,
    dt,
    frequency_hz,
    steps=CHAIN_STEPS,
    kind="raw",
    gain_method="agc",
    velocity_m_ns=None,
    attenuation_db_m=2.0,
    power=1.0,
    max_gain_db=60.0,
    t_ref_ns=None,
):
    """Run a chosen subset of the chain, always in the fixed order.

    The order is time zero, dewow, background (mean-trace) removal, band-pass,
    gain. Windows are those of the web samples (05a/07a): dewow and AGC over
    three centre periods, a band from half to twice the centre frequency.
    With every step and gain_method="agc" the output is the 05a chain, bit for
    bit. ``kind="image"`` never runs time zero (an image has no first break)
    and reports it as skipped.

    gain_method="sec" uses gain_sec with ``velocity_m_ns`` (required) and the
    other SEC parameters; t_ref defaults to one centre period.

    Returns (processed, info). ``info`` has steps_run and steps_skipped in
    order, the time-zero picks (or None), the windows and band edges used, and
    the gain method with its parameters.
    """

    if kind not in ("raw", "image"):
        raise ValueError("kind must be 'raw' or 'image'")
    unknown = [step for step in steps if step not in CHAIN_STEPS]
    if unknown:
        raise ValueError(f"unknown step(s): {', '.join(unknown)}")
    if gain_method not in ("agc", "sec"):
        raise ValueError("gain_method must be 'agc' or 'sec'")
    _scan(data)
    _require_dt(dt)
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")

    # Same arithmetic as 01c processing_windows_ns, so the windows match exactly.
    period_ns = 1e9 / float(frequency_hz)
    window_ns = _CHAIN_PERIODS * period_ns
    info = {
        "kind": kind,
        "steps_run": [],
        "steps_skipped": [],
        "time_zero_picks": None,
        "frequency_hz": float(frequency_hz),
        "period_ns": period_ns,
    }
    values = data
    for step in CHAIN_STEPS:
        if step not in steps or (step == "time_zero" and kind == "image"):
            info["steps_skipped"].append(step)
            continue
        if step == "time_zero":
            values, picks = time_zero(values, dt)
            info["time_zero_picks"] = picks
        elif step == "dewow":
            values = dewow(values, dt, window_ns)
            info["dewow_ns"] = window_ns
        elif step == "background":
            values = remove_background(values)
        elif step == "bandpass":
            low, high = default_band(frequency_hz, 0.5 / float(dt))
            values = bandpass(values, dt, low, high)
            info["band_low_hz"] = float(low)
            info["band_high_hz"] = float(high)
        elif gain_method == "agc":
            values = gain_agc(values, dt, window_ns)
            info["gain_method"] = "agc"
            info["agc_ns"] = window_ns
        else:
            if velocity_m_ns is None:
                raise ValueError("gain_method='sec' needs velocity_m_ns")
            values = gain_sec(
                values, dt, velocity_m_ns, attenuation_db_m, power, max_gain_db,
                t_ref_ns, frequency_hz,
            )
            info["gain_method"] = "sec"
            info["sec"] = {
                "velocity_m_ns": float(velocity_m_ns),
                "attenuation_db_m": float(attenuation_db_m),
                "power": float(power),
                "max_gain_db": float(max_gain_db),
                "t_ref_ns": float(period_ns if t_ref_ns is None else t_ref_ns),
            }
        info["steps_run"].append(step)
    return values, info


def amplitude_spectrum(data, dt):
    """Mean single-sided amplitude spectrum of the traces.

    Averaging the Fourier amplitude across the profile shows which frequencies
    carry the record, and whether a band-pass kept the antenna peak.
    """

    array = _scan(data)
    _require_dt(dt)
    values = np.asarray(array, dtype=np.float64)
    n_samples = values.shape[0]
    spectrum = np.abs(np.fft.rfft(values, axis=0))
    spectrum *= 2.0 / n_samples
    spectrum[0] /= 2.0
    if n_samples % 2 == 0:
        spectrum[-1] /= 2.0
    frequencies = np.fft.rfftfreq(n_samples, d=float(dt))
    return frequencies, spectrum.mean(axis=1)


def _scan(data):
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("data must have shape (samples, traces) with neither axis empty")
    return array


def _require_dt(dt):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a positive sample interval in seconds")


def _first_break(magnitude, method, threshold):
    peak = float(magnitude.max()) if magnitude.size else 0.0
    if peak == 0:
        return 0
    level = threshold * peak
    if method == "threshold":
        above = np.flatnonzero(magnitude >= level)
        return int(above[0]) if above.size else 0

    for index, value in enumerate(magnitude):
        left = magnitude[index - 1] if index else -np.inf
        right = magnitude[index + 1] if index + 1 < magnitude.size else -np.inf
        if value >= level and value >= left and value >= right and value > left:
            return index
    above = np.flatnonzero(magnitude >= level)
    return int(above[0]) if above.size else 0


def _like(data, values):
    return np.asarray(values, dtype=np.asarray(data).dtype)
