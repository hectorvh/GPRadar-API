"""Metadata resolution (user > file > sample > default) and the physical axes.

Precedence (plan 2.6): a value the user sends wins, so a wrong header can be
corrected; otherwise the value read from the file; otherwise, for a bundled
sample, the value in its manifest (source "sample": it only fills gaps the
file leaves, and may be assumed); otherwise the default. When a user value
replaces a different file or sample value, a warning says so. Only
the velocity, the centre frequency and the antenna offset have defaults.
Without a time window or trace spacing the axes stay in samples and traces,
and no depth is given.

eps_r and velocity_m_ns are one value seen two ways (v = c / sqrt(eps_r)), so
they are resolved as a pair: whichever one is known decides both, and both
carry the same source.
"""

from __future__ import annotations

import json
import math

from .errors import ApiError

C_M_NS = 0.299792458  # speed of light in vacuum, m/ns
# eps_r and velocity_m_ns sent together may differ by this much (in velocity).
PAIR_TOLERANCE = 0.01

FIELDS = ("frequency_mhz", "time_window_ns", "trace_spacing_m", "velocity_m_ns", "eps_r", "tx_rx_offset_m")
DEFAULTS = {
    "frequency_mhz": 400.0,  # the simulated training scenes (400 MHz)
    "time_window_ns": None,
    "trace_spacing_m": None,
    "velocity_m_ns": 0.10,  # typical damp soil; depth is approximate
    "eps_r": None,  # always derived from the velocity (0.10 m/ns gives about 8.99)
    "tx_rx_offset_m": 0.0,  # zero offset (transmitter and receiver at one point)
}
# Accepted ranges (inclusive) for user values.
RANGES = {
    "frequency_mhz": (10.0, 3000.0),
    "time_window_ns": (1.0, 5000.0),
    "trace_spacing_m": (0.001, 5.0),
    "velocity_m_ns": (0.01, 0.3),
    "eps_r": (1.0, 81.0),  # air to water
    "tx_rx_offset_m": (0.0, 2.0),
}
PAIR = ("velocity_m_ns", "eps_r")


def parse_metadata(text, max_chars=2000):
    """Parse the ``metadata`` form field. Raises ApiError('invalid_metadata')."""

    if text is None or text.strip() == "":
        return {}
    if len(text) > max_chars:
        raise ApiError("invalid_metadata", f"metadata is longer than {max_chars} characters")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        raise ApiError("invalid_metadata", "metadata must be a JSON object") from None
    if not isinstance(payload, dict):
        raise ApiError("invalid_metadata", "metadata must be a JSON object")
    unknown = sorted(set(payload) - set(FIELDS))
    if unknown:
        raise ApiError("invalid_metadata", f"unknown metadata field(s): {', '.join(unknown)[:200]}")
    out = {}
    for name, value in payload.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ApiError("invalid_metadata", f"{name} must be a number")
        value = float(value)
        low, high = RANGES[name]
        if not math.isfinite(value) or not low <= value <= high:
            raise ApiError("invalid_metadata", f"{name} must be between {low:g} and {high:g}")
        out[name] = value
    return out


def resolve(file_values, user_values, warnings, sample_values=None):
    """Merge into {field: {"value", "source"}} and append notes to ``warnings``.

    ``sample_values`` are a bundled sample's manifest values (source "sample").
    """

    sample_values = sample_values or {}
    resolved = _resolve_velocity(file_values, user_values, warnings, sample_values)
    for name in FIELDS:
        if name in PAIR:
            continue
        user_value = user_values.get(name)
        found = _first_known((file_values.get(name), "file"), (sample_values.get(name), "sample"))
        if user_value is not None:
            resolved[name] = {"value": float(user_value), "source": "user"}
            if found and not math.isclose(user_value, found[0], rel_tol=1e-3):
                warnings.append(
                    f"{name}: the value sent ({user_value:g}) replaced the {found[1]}'s ({found[0]:g})."
                )
        elif found:
            resolved[name] = {"value": float(found[0]), "source": found[1]}
        else:
            resolved[name] = {"value": DEFAULTS[name], "source": "default"}
    return {name: resolved[name] for name in FIELDS}


def _first_known(*candidates):
    """The first (value, source) whose value is not None, or None."""

    return next(((value, source) for value, source in candidates if value is not None), None)


def velocity_from_eps_r(eps_r):
    return C_M_NS / math.sqrt(eps_r)


def eps_r_from_velocity(velocity_m_ns):
    return (C_M_NS / velocity_m_ns) ** 2


def _resolve_velocity(file_values, user_values, warnings, sample_values=None):
    """velocity_m_ns and eps_r as one consistent pair, both with the same source.

    User > file > sample > default as for the other fields; within a level the
    velocity is used if given, else it is derived from eps_r, and the pair takes
    that level's source. eps_r is then derived from that velocity, so the pair
    always matches exactly. A user who sends both gets an error if they differ
    by more than PAIR_TOLERANCE.
    """

    user_velocity = user_values.get("velocity_m_ns")
    user_eps_r = user_values.get("eps_r")
    if user_velocity is not None and user_eps_r is not None:
        if abs(velocity_from_eps_r(user_eps_r) - user_velocity) > PAIR_TOLERANCE * user_velocity:
            raise ApiError("invalid_metadata", "eps_r and velocity_m_ns disagree; send one of them")

    found = _first_known(
        (_level_velocity(file_values), "file"), (_level_velocity(sample_values or {}), "sample")
    )

    if user_velocity is not None or user_eps_r is not None:
        sent = "velocity_m_ns" if user_velocity is not None else "eps_r"
        velocity = float(user_velocity) if user_velocity is not None else velocity_from_eps_r(user_eps_r)
        source = "user"
        if found and not math.isclose(velocity, found[0], rel_tol=1e-3):
            if sent == "velocity_m_ns":
                warnings.append(
                    f"velocity_m_ns: the value sent ({velocity:g}) replaced the {found[1]}'s ({found[0]:g})."
                )
            else:
                warnings.append(
                    f"eps_r: the value sent ({user_eps_r:g}) replaced the {found[1]}'s "
                    f"({eps_r_from_velocity(found[0]):g})."
                )
    elif found:
        velocity, source = float(found[0]), found[1]
    else:
        velocity, source = DEFAULTS["velocity_m_ns"], "default"
    return {
        "velocity_m_ns": {"value": velocity, "source": source},
        "eps_r": {"value": eps_r_from_velocity(velocity), "source": source},
    }


def _level_velocity(values):
    """The velocity one level gives: its velocity_m_ns, else derived from its eps_r, else None."""

    if values.get("velocity_m_ns") is not None:
        return values["velocity_m_ns"]
    if values.get("eps_r") is not None:
        return velocity_from_eps_r(values["eps_r"])
    return None


def value(metadata, name):
    return metadata[name]["value"]


def build_axes(metadata, n_traces, n_samples):
    """Axis extents of the image edges (for drawing with ``box_norm``)."""

    spacing = value(metadata, "trace_spacing_m")
    window = value(metadata, "time_window_ns")
    velocity = value(metadata, "velocity_m_ns")
    x = (
        {"unit": "m", "min": 0.0, "max": _r(n_traces * spacing)}
        if spacing
        else {"unit": "trace", "min": 0.0, "max": float(n_traces)}
    )
    y = (
        {"unit": "ns", "min": 0.0, "max": _r(window)}
        if window
        else {"unit": "sample", "min": 0.0, "max": float(n_samples)}
    )
    depth = (
        {"unit": "m", "min": 0.0, "max": _r(velocity * window / 2.0), "velocity_m_ns": velocity}
        if window
        else None
    )
    return {"x": x, "y": y, "depth": depth}


def apex(box_px, image_w, image_h, n_traces, n_samples, metadata):
    """Top centre of the box, in traces/samples and, when known, metres and ns.

    twt_ns = y_min / height x time_window_ns; distance_m = x_centre_trace x
    trace_spacing_m; depth_m = velocity x twt_ns / 2 (approximate).
    """

    # The apex is the box's top centre, not the fitted circle. A box cut by the
    # image edge is not centred on its hyperbola, so distance_m can be far from
    # the target (2.99 m against 2.53 m on the gprMax sample). Clients should
    # place targets with circle.x_m (and circle.top_depth_m) when a circle is given.

    x_centre = 0.5 * (box_px[0] + box_px[2])
    trace = x_centre / image_w * n_traces
    sample = box_px[1] / image_h * n_samples
    out = {"trace": _r(trace), "sample": _r(sample)}
    spacing = value(metadata, "trace_spacing_m")
    window = value(metadata, "time_window_ns")
    if spacing:
        out["distance_m"] = _r(trace * spacing)
    if window:
        twt = box_px[1] / image_h * window
        out["twt_ns"] = _r(twt)
        out["depth_m"] = _r(value(metadata, "velocity_m_ns") * twt / 2.0)
    return out


def _r(number, digits=4):
    return round(float(number), digits)
