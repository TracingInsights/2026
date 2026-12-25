"""
Season Session Telemetry Extraction Script
==========================================
Extracts telemetry data from non-testing F1 season sessions.

Output directory:
{event_name}/{session_name}/

Per session also writes session_laptimes.json (merged from all drivers'
laptimes.json, alphabetical driver order).

Standalone cache:
cache

Performance (see fast_telemetry.py):
    * livetiming pages are prefetched in parallel before Session.load()
    * CarData.z / Position.z streams are parsed by vectorised, forked parsers
    * per-lap telemetry is computed with a numpy re-implementation of
      FastF1's Laps.get_telemetry() (identical output, ~100x faster), with
      FastF1 as the fallback for any lap that does not fit the fast path
    * drivers are processed in forked worker processes
      (F1_EXTRACT_WORKERS overrides the worker count, default: CPU count)
"""

import gc
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import fastf1
import numpy as np
import orjson
import pandas as pd
import psutil
import requests

from fast_telemetry import (
    FastLapTelemetry,
    default_workers,
    fork_map,
    install_fast_api_parsers,
    prefetch_session_pages,
    telemetry_frame_to_arrays,
)
from utils import build_circuit_details, build_session_info, get_mv_circuit_payload

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------

DEFAULT_YEAR = 2026
# Uncomment one or more events to process.
TARGET_EVENT_NAMES_LIST = [
    # "Australian Grand Prix",
    # "Chinese Grand Prix",
    # "Japanese Grand Prix",

    # "Miami Grand Prix",

    # "Monaco Grand Prix",
    # "Barcelona Grand Prix",

    # "Canadian Grand Prix",
    # "Austrian Grand Prix",
    # "British Grand Prix",
    # "Belgian Grand Prix",
    # "Hungarian Grand Prix",
    # "Bahrain Grand Prix",
    # "Saudi Arabian Grand Prix",
    # "Spanish Grand Prix",
    # "Dutch Grand Prix",
    # "Italian Grand Prix",
    # "Spanish Grand Prix",
    # "Azerbaijan Grand Prix",
    # "Bahrain Grand Prix",
    # "Singapore Grand Prix",
    # "United States Grand Prix",
    # "Mexico City Grand Prix",
    # "São Paulo Grand Prix",
    # "Las Vegas Grand Prix",
    # "Qatar Grand Prix",
    "Abu Dhabi Grand Prix",
]
TARGET_EVENT_NAMES = [e.strip() for e in TARGET_EVENT_NAMES_LIST if e.strip()]
if not TARGET_EVENT_NAMES:
    raise ValueError("Set at least one active event in TARGET_EVENT_NAMES_LIST.")
AVAILABLE_SESSIONS = [
    "Practice 1",
    "Practice 2",
    "Practice 3",
    "Qualifying",
    "Sprint Qualifying",
    "Sprint",
    "Race",
]
# Select one or more sessions from AVAILABLE_SESSIONS.
TARGET_SESSIONS = [
    # "Practice 1",
    # "Practice 2",
    # "Practice 3",
    "Qualifying",
    # "Sprint Qualifying",
    # "Sprint",
    # "Race",
]
invalid_target_sessions = sorted(set(TARGET_SESSIONS) - set(AVAILABLE_SESSIONS))
if invalid_target_sessions:
    raise ValueError(
        "Invalid TARGET_SESSIONS value(s): " + ", ".join(invalid_target_sessions)
    )
PROTO = "https"
HOST = "api.multiviewer.app"
HEADERS = {"User-Agent": "FastF1/"}
ORJSON_OPTS = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS
EPS = np.finfo(float).eps

# Pre-allocated smoothing kernels
_KERNEL_3 = np.ones(3, dtype=np.float64) / 3.0
_KERNEL_9 = np.ones(9, dtype=np.float64) / 9.0

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("session_extraction.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("session_extractor")
logging.getLogger("fastf1").setLevel(logging.WARNING)
logging.getLogger("fastf1").propagate = False

_MISSING_TEXT_VALUES = frozenset(
    {
        "",
        "null",
        "nan",
        "nat",
        "none",
        "inf",
        "-inf",
        "infinity",
        "-infinity",
    }
)
_MISSING_TEXT_LIST = list(_MISSING_TEXT_VALUES)


# ---------------------------------------------------------------------------
# Helper Functions (Copied from main_optimized.py for standalone execution)
# ---------------------------------------------------------------------------
def _write_json(path: str, obj, normalize_missing: bool = False) -> None:
    if normalize_missing:
        obj = _normalize_missing_for_json(obj)
    with open(path, "wb") as f:
        f.write(orjson.dumps(obj, option=ORJSON_OPTS))


def _td_col_to_seconds(series: pd.Series) -> list:
    if series.empty:
        return []
    seconds = series.dt.total_seconds().to_numpy()
    mask = series.isna().to_numpy()
    out = np.round(seconds, 3).astype(object)
    out[mask] = "None"
    return out.tolist()


def _col_to_list_str_or_none(col) -> list:
    if isinstance(col, np.ndarray):
        vals = col
    else:
        if col.empty:
            return []
        vals = col.to_numpy()
    if len(vals) == 0:
        return []
    mask = pd.isna(vals)
    valid = ~mask
    out = np.empty(vals.shape, dtype=object)
    out[mask] = "None"
    valid_vals = vals[valid]
    s_vals = np.array([str(v).strip().lower() for v in valid_vals])
    missing_mask = np.isin(s_vals, _MISSING_TEXT_LIST)
    str_vals = np.array([str(v) for v in valid_vals])
    out[valid] = np.where(missing_mask, "None", str_vals)
    return out.tolist()


def _col_to_list_int_or_none(series: pd.Series) -> list:
    if series.empty:
        return []
    vals = series.to_numpy()
    mask = pd.isna(vals)
    out = np.empty(vals.shape, dtype=object)
    out[mask] = "None"
    out[~mask] = vals[~mask].astype(int)
    return out.tolist()


def _col_to_list_bool_or_none(series: pd.Series) -> list:
    if series.empty:
        return []
    vals = series.to_numpy()
    mask = pd.isna(vals)
    out = np.empty(vals.shape, dtype=object)
    out[mask] = "None"
    out[~mask] = vals[~mask].astype(bool)
    return out.tolist()


def _series_to_json_list(series: pd.Series) -> list:
    if series.empty:
        return []

    if pd.api.types.is_timedelta64_dtype(series.dtype):
        return _td_col_to_seconds(series)

    vals = series.to_numpy()
    if pd.api.types.is_float_dtype(series.dtype):
        vals_f = vals.astype(np.float64, copy=False)
        mask = ~np.isfinite(vals_f)
    else:
        mask = pd.isna(vals)
    out = np.empty(vals.shape, dtype=object)
    out[mask] = "None"

    valid = ~mask
    if not valid.any():
        return out.tolist()

    if pd.api.types.is_bool_dtype(series.dtype):
        out[valid] = vals[valid].astype(bool)
    elif pd.api.types.is_integer_dtype(series.dtype):
        out[valid] = vals[valid].astype(int)
    elif pd.api.types.is_float_dtype(series.dtype):
        out[valid] = vals[valid].astype(float)
    else:
        valid_vals = vals[valid]
        s_vals = np.array([str(v).strip().lower() for v in valid_vals])
        missing_mask = np.isin(s_vals, _MISSING_TEXT_LIST)
        str_vals = np.array([str(v) for v in valid_vals])
        out[valid] = np.where(missing_mask, "None", str_vals)

    return out.tolist()


def _scalar_to_json_primitive_or_none(value):
    if isinstance(value, (float, np.floating)):
        return "None" if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, str):
        return "None" if value.strip().lower() in _MISSING_TEXT_VALUES else value
    if pd.isna(value):
        return "None"
    return value


def _normalize_missing_for_json(value):
    if isinstance(value, dict):
        return {k: _normalize_missing_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_missing_for_json(v) for v in value]
    if isinstance(value, tuple):
        return [_normalize_missing_for_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_normalize_missing_for_json(v) for v in value.tolist()]
    return _scalar_to_json_primitive_or_none(value)


def _dataframe_to_column_lists(df: pd.DataFrame) -> Dict[str, list]:
    if df is None or df.empty:
        return {}
    return {col: _series_to_json_list(df[col]) for col in df.columns}


_LAP_WEATHER_COL_MAP = (
    ("wT", "Time"),
    ("wAT", "AirTemp"),
    ("wH", "Humidity"),
    ("wP", "Pressure"),
    ("wR", "Rainfall"),
    ("wTT", "TrackTemp"),
    ("wWD", "WindDirection"),
    ("wWS", "WindSpeed"),
)
LAP_WEATHER_KEYS = tuple(k for k, _ in _LAP_WEATHER_COL_MAP)

# Fixed column order for per-driver / session laptimes (matches laps_data).
_LAPTIMES_KEYS = (
    "time", "lap", "compound", "stint",
    "s1", "s2", "s3", "life", "pos", "status", "pb",
    "sesT", "drv", "dNum", "pout", "pin",
    "s1T", "s2T", "s3T", "vi1", "vi2",
    "vfl", "vst", "fresh", "team", "lST",
    "lSD", "del", "delR", "ff1G", "iacc",
    "qs",
    *LAP_WEATHER_KEYS,
)

_RCM_COL_MAP = (
    ("time", "Time"),
    ("cat", "Category"),
    ("msg", "Message"),
    ("status", "Status"),
    ("flag", "Flag"),
    ("scope", "Scope"),
    ("sector", "Sector"),
    ("dNum", "RacingNumber"),
    ("lap", "Lap"),
)


def _session_weather_to_column_lists(weather_df: pd.DataFrame) -> Dict[str, list]:
    if weather_df is None or weather_df.empty:
        return {}

    out: Dict[str, list] = {}
    for short_key, weather_col in _LAP_WEATHER_COL_MAP:
        if weather_col in weather_df.columns:
            out[short_key] = _series_to_json_list(weather_df[weather_col])
    return out


def _session_rcm_to_column_lists(rcm_df: pd.DataFrame) -> Dict[str, list]:
    if rcm_df is None or rcm_df.empty:
        return {}

    out: Dict[str, list] = {}
    for short_key, rcm_col in _RCM_COL_MAP:
        if rcm_col in rcm_df.columns:
            out[short_key] = _series_to_json_list(rcm_df[rcm_col])
    return out


def _lap_weather_to_column_lists(
    laps: pd.DataFrame, weather_df: pd.DataFrame = None
) -> Dict[str, list]:
    n_laps = len(laps)
    if n_laps == 0:
        return {k: [] for k in LAP_WEATHER_KEYS}

    none_row = ["None"] * n_laps
    out = {k: none_row.copy() for k in LAP_WEATHER_KEYS}

    if weather_df is None:
        if not hasattr(laps, "get_weather_data"):
            return out
        try:
            weather_df = laps.get_weather_data()
        except Exception:
            return out

    if weather_df is None:
        return out

    for short_key, weather_col in _LAP_WEATHER_COL_MAP:
        if weather_col not in weather_df.columns:
            continue

        values = _series_to_json_list(weather_df[weather_col])
        if len(values) < n_laps:
            values.extend(["None"] * (n_laps - len(values)))
        elif len(values) > n_laps:
            values = values[:n_laps]
        out[short_key] = values

    return out


def _qualifying_session_name(
    session_name: Optional[str],
) -> Optional[Tuple[str, str, str]]:
    if not session_name:
        return None

    normalized = session_name.strip().lower()
    if normalized == "qualifying":
        return ("Q1", "Q2", "Q3")
    if normalized in ("sprint qualifying", "sprint shootout"):
        return ("SQ1", "SQ2", "SQ3")
    return None


def _laps_to_quali_segment(
    driver: str,
    driver_laps: pd.DataFrame,
    f1session: fastf1.core.Session,
    session_name: Optional[str],
) -> list:
    if driver_laps.empty:
        return []

    quali_segments = _qualifying_session_name(session_name)
    if quali_segments is None:
        return ["None"] * len(driver_laps)

    try:
        split_laps = f1session.laps.split_qualifying_sessions()
    except Exception as exc:
        logger.warning(
            "Could not split qualifying sessions for %s in %s: %s",
            driver,
            session_name,
            exc,
        )
        return ["None"] * len(driver_laps)

    lap_to_segment = {}
    for session_laps, segment_name in zip(split_laps, quali_segments):
        if session_laps is None or session_laps.empty:
            continue
        session_driver_laps = session_laps.pick_drivers(driver)
        if session_driver_laps.empty:
            continue
        for lap_num in session_driver_laps["LapNumber"].tolist():
            lap_to_segment[lap_num] = segment_name

    return [
        lap_to_segment.get(lap_num, "None")
        for lap_num in driver_laps["LapNumber"].tolist()
    ]


def _array_to_list_float_or_none(arr: np.ndarray) -> list:
    if arr.size == 0:
        return []
    valid = np.isfinite(arr)
    if valid.all():
        return arr.tolist()
    out = np.empty(arr.shape, dtype=object)
    out[~valid] = "None"
    out[valid] = arr[valid]
    return out.tolist()


def _array_to_list_int_or_none(arr: np.ndarray) -> list:
    if arr.size == 0:
        return []
    mask = ~np.isfinite(arr)
    if not mask.any():
        return arr.astype(int).tolist()
    out = np.empty(arr.shape, dtype=object)
    out[mask] = "None"
    out[~mask] = arr[~mask].astype(int)
    return out.tolist()


def _smooth_outliers(arr: np.ndarray, threshold: float, use_abs: bool) -> None:
    if use_abs:
        mask = np.abs(arr) > threshold
    else:
        mask = arr > threshold
    if mask.any():
        indices = np.where(mask)[0]
        indices = indices[(indices >= 1) & (indices < len(arr) - 1)]
        if len(indices) > 0:
            arr[indices] = arr[indices - 1]


def _smooth(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Moving average, as long as ``values``.

    For a lap shorter than the kernel, ``mode="same"`` returns ``len(kernel)`` values.
    """
    if len(values) >= len(kernel):
        return np.convolve(values, kernel, mode="same")
    start = (len(kernel) - 1) // 2
    return np.convolve(values, kernel)[start : start + len(values)]


def _compute_accelerations(
    speed: np.ndarray,
    time_arr: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Convert speed km/h -> m/s as float64
    vx = speed * (1.0 / 3.6)
    if vx.dtype != np.float64:
        vx = vx.astype(np.float64)
    time_f = (time_arr / np.timedelta64(1, "s")).astype(np.float64)

    # Ensure float64 only when needed
    x_f = x if x.dtype == np.float64 else x.astype(np.float64)
    y_f = y if y.dtype == np.float64 else y.astype(np.float64)
    z_f = z if z.dtype == np.float64 else z.astype(np.float64)
    dist_f = dist if dist.dtype == np.float64 else dist.astype(np.float64)

    # --- X acceleration ---
    dtime = np.gradient(time_f)
    ax = np.gradient(vx) / dtime
    _smooth_outliers(ax, 25.0, use_abs=False)
    ax = _smooth(ax, _KERNEL_3)

    # --- Shared gradient for Y and Z ---
    dx = np.gradient(x_f)
    ds = np.gradient(dist_f)

    # --- Y acceleration ---
    dy = np.gradient(y_f)
    theta = np.arctan2(dy, dx + EPS)
    theta[0] = theta[1]
    dtheta = np.gradient(np.unwrap(theta))
    _smooth_outliers(dtheta, 0.5, use_abs=True)
    C = dtheta / (ds + 0.0001)
    ay = np.square(vx) * C
    ay[np.abs(ay) > 150] = 0
    ay = _smooth(ay, _KERNEL_9)

    # --- Z acceleration ---
    dz = np.gradient(z_f)
    z_theta = np.arctan2(dz, dx + EPS)
    z_theta[0] = z_theta[1]
    z_dtheta = np.gradient(np.unwrap(z_theta))
    _smooth_outliers(z_dtheta, 0.5, use_abs=True)
    z_C = z_dtheta / (ds + 0.0001)
    az = np.square(vx) * z_C
    az[np.abs(az) > 150] = 0
    az = _smooth(az, _KERNEL_9)

    return ax, ay, az, time_f


def _process_telemetry_to_dict(telemetry: Dict[str, np.ndarray], data_key: str) -> dict:
    """Build the per-lap JSON payload from telemetry channel arrays.

    ``telemetry`` maps channel name -> numpy array, as produced by
    ``FastLapTelemetry.lap_arrays()`` or ``telemetry_frame_to_arrays()``.
    """
    time_arr = telemetry["Time"]
    speed = telemetry["Speed"]
    x = telemetry["X"]
    y = telemetry["Y"]
    z = telemetry["Z"]
    dist = telemetry["Distance"]

    ax, ay, az, time_s = _compute_accelerations(speed, time_arr, x, y, z, dist)

    drs_raw = telemetry["DRS"]
    drs = np.isin(drs_raw, [10, 12, 14]).astype(np.int8)
    brake = telemetry["Brake"].astype(bool).astype(np.int8)
    driver_ahead = telemetry["DriverAhead"]
    distance_to_driver_ahead = telemetry["DistanceToDriverAhead"]

    return {
        "tel": {
            "time": _array_to_list_float_or_none(time_s),
            "rpm": _array_to_list_float_or_none(telemetry["RPM"]),
            "speed": _array_to_list_float_or_none(speed),
            "gear": _array_to_list_int_or_none(telemetry["nGear"]),
            "throttle": _array_to_list_float_or_none(telemetry["Throttle"]),
            "brake": _array_to_list_int_or_none(brake),
            "drs": _array_to_list_int_or_none(drs),
            "distance": _array_to_list_float_or_none(dist),
            "rel_distance": _array_to_list_float_or_none(
                telemetry["RelativeDistance"]
            ),
            "DriverAhead": _col_to_list_str_or_none(driver_ahead),
            "DistanceToDriverAhead": _array_to_list_float_or_none(
                distance_to_driver_ahead
            ),
            "acc_x": _array_to_list_float_or_none(ax),
            "acc_y": _array_to_list_float_or_none(ay),
            "acc_z": _array_to_list_float_or_none(az),
            "x": _array_to_list_float_or_none(x),
            "y": _array_to_list_float_or_none(y),
            "z": _array_to_list_float_or_none(z),
            "dataKey": data_key,
        }
    }


# Circuit section breakdowns: sections/<circuit>.json divides the lap into
# straights and low/medium/high-speed sections as a percentage of the total
# lap distance, e.g. sections/marina-bay-street-circuit.json:
#     [["Straight", 0.00, 5.96], ["Low", 5.96, 13.44], ...]
# Each event is mapped explicitly to its sections file below; there is no
# fuzzy matching on event or circuit names. Events without an entry (no
# breakdown for their circuit yet) get no sections.
SECTIONS_DIR = "sections"
VALID_SECTION_TYPES = {"Straight", "Low", "Medium", "High"}

# Event name -> sections/ file name (without the .json extension).
EVENT_SECTIONS_FILE = {
    "Australian Grand Prix": "albert-park-circuit",
    "Austrian Grand Prix": "red-bull-ring",
    "Azerbaijan Grand Prix": "baku-city-circuit",
    # No "Bahrain Grand Prix": held at Sepang (Kuala Lumpur) in 2026, which
    # has no sections file.
    "Barcelona Grand Prix": "circuit-de-barcelona-catalunya",
    "Belgian Grand Prix": "circuit-de-spa-francorchamps",
    "British Grand Prix": "silverstone",
    "Canadian Grand Prix": "canada",
    "Chinese Grand Prix": "shanghai-international-circuit",
    "Japanese Grand Prix": "suzuka-circuit",
    "Dutch Grand Prix": "circuit-zandvoort",
    "Emilia Romagna Grand Prix": "emilia",
    "Hungarian Grand Prix": "hungary",
    "Italian Grand Prix": "monza",
    "Miami Grand Prix": "miami-international-autodrome",
    "Monaco Grand Prix": "circuit-de-monaco",
    "Saudi Arabian Grand Prix": "jeddah-corniche-circuit",
    "Singapore Grand Prix": "marina-bay-street-circuit",
    "Qatar Grand Prix": "lusail-international-circuit",
    "Abu Dhabi Grand Prix": "yas-marina-circuit",
    "United States Grand Prix": "circuit-of-the-americas",
    "Mexico City Grand Prix": "autodrome-hermanos-rodriguez",
    "São Paulo Grand Prix": "interlagos-circuit",
    "Pre-Season Testing": "bahrain-international-circuit",
    "Pre-Season Testing 1": "bahrain-international-circuit",
    "Pre-Season Testing 2": "bahrain-international-circuit",
}


def _load_circuit_sections(event_name) -> Optional[List[Tuple[str, float, float]]]:
    """Load the sections file mapped to this event in EVENT_SECTIONS_FILE.

    Sections are [type, start_percent, end_percent] rows where the bounds are
    a percentage of the total lap distance. Returns None when the event has
    no mapped sections file.
    """
    stem = EVENT_SECTIONS_FILE.get(event_name)
    if stem is None:
        return None

    path = os.path.join(SECTIONS_DIR, f"{stem}.json")
    try:
        with open(path, "rb") as f:
            raw = orjson.loads(f.read())
        if not isinstance(raw, list) or not raw:
            raise ValueError("must be a non-empty list of section rows")
        rows = []
        for entry in raw:
            if isinstance(entry, dict):
                section_type = entry.get("Type") or entry.get("type")
                start = entry.get("StartPercent", entry.get("start"))
                end = entry.get("EndPercent", entry.get("end"))
            else:
                section_type, start, end = entry[0], entry[1], entry[2]
            section_type = str(section_type).strip().capitalize()
            if section_type not in VALID_SECTION_TYPES:
                raise ValueError(f"invalid section type {section_type!r}")
            start = float(start)
            end = float(end)
            if not 0.0 <= start < end <= 100.0:
                raise ValueError(f"invalid section bounds {start}-{end}")
            rows.append((section_type, start, end))
        return rows
    except Exception as e:
        logger.error(f"Error loading circuit sections from {path}: {e}")
        return None


def _get_reference_lap_distance(
    f1session, fast: Optional[FastLapTelemetry] = None
) -> Optional[float]:
    """Total lap distance (meters) of the fastest lap, the reference lap."""
    try:
        fastest_lap = f1session.laps.pick_fastest()
        if fastest_lap is None:
            return None
        distance = None
        if fast is not None:
            arrays = fast.lap_arrays(
                fastest_lap["DriverNumber"],
                fastest_lap["LapStartTime"],
                fastest_lap["Time"],
            )
            if arrays is not None:
                lap_distance = arrays["Distance"]
                if lap_distance.size and not np.isnan(lap_distance).all():
                    distance = float(np.nanmax(lap_distance))
        if distance is None:
            telemetry = fastest_lap.get_telemetry()
            if telemetry is None or telemetry.empty:
                return None
            distance = float(telemetry["Distance"].max())
        return distance if distance > 0 else None
    except Exception as e:
        logger.debug(f"Could not determine reference lap distance: {e}")
        return None


def _section_for_distance(
    distance, section_rows, reference_lap_distance
) -> Optional[str]:
    """Return the section (Straight/Low/Medium/High) containing this distance."""
    if not section_rows or reference_lap_distance is None:
        return None
    if distance is None or isinstance(distance, str):
        return None
    try:
        percent = float(distance) / reference_lap_distance * 100.0
    except (TypeError, ValueError):
        return None
    if percent != percent:  # NaN
        return None
    for index, (section_type, start, end) in enumerate(section_rows):
        if start <= percent < end:
            return section_type
        if index == len(section_rows) - 1 and percent >= end:
            return section_type
    return None


def _add_sections_to_corner_info(
    corner_info: Dict, section_rows, reference_lap_distance
) -> None:
    """Add the circuit's section breakdown to corners.json data.

    The section bands are stored as parallel column lists. Distances and the
    per-corner classification are resolved against the reference (fastest)
    lap's total lap distance.
    """
    section_rows = section_rows or []
    distances = corner_info.get("Distance") or []
    corner_info["Section"] = [
        _section_for_distance(distance, section_rows, reference_lap_distance)
        for distance in distances
    ]
    corner_info["SectionType"] = [row[0] for row in section_rows]
    corner_info["SectionStartPercent"] = [row[1] for row in section_rows]
    corner_info["SectionEndPercent"] = [row[2] for row in section_rows]
    if section_rows and reference_lap_distance is not None:
        corner_info["SectionStartDistance"] = [
            row[1] / 100.0 * reference_lap_distance for row in section_rows
        ]
        corner_info["SectionEndDistance"] = [
            row[2] / 100.0 * reference_lap_distance for row in section_rows
        ]
    else:
        corner_info["SectionStartDistance"] = [None] * len(section_rows)
        corner_info["SectionEndDistance"] = [None] * len(section_rows)


def check_memory_usage(threshold_percent=80, session_cache=None, circuit_cache=None):
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    memory_percent = process.memory_percent()

    logger.info(
        f"Current memory usage: {memory_percent:.2f}% "
        f"({memory_info.rss / 1024 / 1024:.2f} MB)"
    )

    if memory_percent > threshold_percent:
        logger.warning(
            f"Memory usage exceeds {threshold_percent}% threshold, clearing caches"
        )
        if session_cache is not None:
            session_cache.clear()
        if circuit_cache is not None:
            circuit_cache.clear()
        gc.collect()

        new_pct = psutil.Process(os.getpid()).memory_percent()
        logger.info(f"New memory usage after clearing caches: {new_pct:.2f}%")
        return True

    return False


# ---------------------------------------------------------------------------
# Per-driver worker job (runs in forked processes, state is inherited)
# ---------------------------------------------------------------------------
_DRIVER_JOB_STATE: Optional[dict] = None


def _driver_job(job: Tuple[int, int, str]) -> Optional[Dict[str, list]]:
    """Process one driver using the state set up by ``process_event_session``.

    Runs inside a forked worker (or inline when running sequentially), so
    the loaded session is shared copy-on-write instead of being pickled.
    """
    i, total, driver = job
    state = _DRIVER_JOB_STATE
    logger.info(f"Processing driver {driver} ({i}/{total})")
    return state["extractor"].process_driver(
        state["event_name"],
        state["session_name"],
        driver,
        state["base_dir"],
        state["f1session"],
        state["session_weather_df"],
        state["fast"],
    )


# ---------------------------------------------------------------------------
# Season Session Extractor
# ---------------------------------------------------------------------------
class SeasonSessionExtractor:
    """Extract telemetry from non-testing season sessions."""

    def __init__(self, year: int = DEFAULT_YEAR):
        self.year = year
        self._session_cache: Dict[str, fastf1.core.Session] = {}
        self._circuit_cache: Dict[str, dict] = {}

    @staticmethod
    def _fix_missing_retired_on_track_laps(f1session: fastf1.core.Session) -> int:
        """Add partial last laps for cars that stopped on track.

        FastF1's ``_fix_missing_laps_retired_on_track`` skips generation when
        *any* prior session-status is ``Finished``. That is wrong for
        multi-segment sessions (Qualifying / Sprint Qualifying): Q1/Q2 already
        emit ``Finished`` before a Q3 crash, so the crash lap is dropped
        (e.g. VER lap 11, 2026 Austrian GP Qualifying).

        Mirror FastF1's generation logic, but treat the driver as finished only
        when the *latest* status at/before the last lap end is ``Finished``.
        """
        if not hasattr(f1session, "_laps") or f1session._laps is None:
            return 0
        if not hasattr(f1session, "session_status") or f1session.session_status is None:
            return 0

        laps = f1session._laps
        if laps.empty or "DriverNumber" not in laps.columns:
            return 0

        session_status = f1session.session_status
        car_data = getattr(f1session, "_car_data", None) or {}
        total_laps = getattr(f1session, "_total_laps", None)
        added = 0
        new_rows: List[pd.DataFrame] = []

        for drv in laps["DriverNumber"].unique():
            drv_laps = laps[laps["DriverNumber"] == drv]
            if drv_laps.empty:
                continue

            if len(drv_laps) == 1 and bool(drv_laps["FastF1Generated"].iloc[0]):
                continue

            ref_time = drv_laps["Time"].iloc[-1]
            if pd.isna(ref_time):
                ref_time = drv_laps["LapStartTime"].iloc[-1]
            if pd.isna(ref_time):
                continue

            next_statuses = session_status[session_status["Time"] > ref_time]
            prev_statuses = session_status[session_status["Time"] <= ref_time]

            if total_laps is not None and drv_laps["LapNumber"].max() == total_laps:
                continue

            # FastF1 bug: used .any() on Finished, which fires after Q1/Q2.
            if (
                not prev_statuses.empty
                and prev_statuses["Status"].iloc[-1] == "Finished"
            ):
                continue

            if next_statuses.empty or not (next_statuses["Status"] == "Finished").any():
                continue

            if not pd.isna(drv_laps["PitInTime"].iloc[-1]):
                continue

            if total_laps is not None and drv_laps.shape[0] >= total_laps:
                continue

            if (
                len(drv_laps) >= 2
                and not pd.isna(drv_laps["PitInTime"].iloc[-2])
                and pd.isna(drv_laps["PitOutTime"].iloc[-1])
            ):
                continue

            next_status = next_statuses.iloc[0]
            if next_status["Status"] == "Aborted":
                assumed_end_time = next_status["Time"]
            else:
                assumed_end_time = None
                if drv in car_data:
                    try:
                        assumed_end_time = car_data[drv].loc[
                            (car_data[drv]["SessionTime"] > ref_time)
                            & (car_data[drv]["Speed"] == 0.0)
                        ].iloc[0]["SessionTime"]
                    except (IndexError, KeyError):
                        assumed_end_time = None
                if assumed_end_time is None:
                    assumed_end_time = ref_time + pd.Timedelta(150, "sec")

            new_last = pd.DataFrame(
                {
                    "LapStartTime": [drv_laps["Time"].iloc[-1]],
                    "Time": [assumed_end_time],
                    "Driver": [drv_laps["Driver"].iloc[-1]],
                    "DriverNumber": [drv_laps["DriverNumber"].iloc[-1]],
                    "Team": [drv_laps["Team"].iloc[-1]],
                    "LapNumber": [drv_laps["LapNumber"].iloc[-1] + 1],
                    "Stint": [drv_laps["Stint"].iloc[-1]],
                    "Compound": [drv_laps["Compound"].iloc[-1]],
                    "TyreLife": [drv_laps["TyreLife"].iloc[-1] + 1],
                    "FreshTyre": [drv_laps["FreshTyre"].iloc[-1]],
                    "Position": [np.nan],
                    "FastF1Generated": [True],
                    "IsAccurate": [False],
                }
            )
            if hasattr(f1session, "_add_track_status_to_laps"):
                f1session._add_track_status_to_laps(new_last)
            new_rows.append(new_last)
            added += 1
            logger.info(
                "Added retired-on-track lap %s for driver %s "
                "(FastF1 skipped it due to multi-segment Finished status)",
                int(new_last["LapNumber"].iloc[0]),
                drv_laps["Driver"].iloc[-1],
            )

        if not new_rows:
            return 0

        f1session._laps = (
            pd.concat([f1session._laps, *new_rows], ignore_index=True)
            .__finalize__(f1session._laps)
            .sort_values(by=["DriverNumber", "LapNumber"])
            .reset_index(drop=True)
        )
        return added

    def get_session(
        self, event_name: str, session_name: str, load_telemetry: bool = True
    ) -> fastf1.core.Session:
        cache_key = f"{self.year}-{event_name}-{session_name}"
        cached = self._session_cache.get(cache_key)

        if cached is not None:
            if load_telemetry and not getattr(cached, "_telemetry_loaded", False):
                prefetch_session_pages(cached, telemetry=True)
                cached.load(telemetry=True, weather=True, messages=True)
                cached._telemetry_loaded = True
                self._session_cache[cache_key] = cached
            # Idempotent: safe on cache hits; needed after late telemetry load.
            self._fix_missing_retired_on_track_laps(cached)
            return cached

        f1session = fastf1.get_session(self.year, event_name, session_name)
        # Download all pages in parallel so that Session.load() is served
        # from the HTTP cache instead of fetching them one after another.
        prefetch_session_pages(f1session, telemetry=load_telemetry)
        load_start = time.time()
        f1session.load(telemetry=load_telemetry, weather=True, messages=True)
        logger.info(
            f"Loaded {event_name} {session_name} in {time.time() - load_start:.1f}s"
        )
        f1session._telemetry_loaded = load_telemetry
        self._fix_missing_retired_on_track_laps(f1session)
        self._session_cache[cache_key] = f1session
        return f1session

    def session_drivers(
        self, event_name: str, session_name: str, f1session: fastf1.core.Session = None
    ) -> Dict[str, List[Dict[str, str]]]:
        try:
            if f1session is None:
                f1session = self.get_session(event_name, session_name)
            laps = f1session.laps
            driver_cols = ["Driver", "Team"]
            has_driver_number = "DriverNumber" in laps.columns
            if has_driver_number:
                driver_cols.append("DriverNumber")
            driver_team = laps.drop_duplicates(subset="Driver")[driver_cols]

            results = f1session.results
            result_by_abbr = {}
            result_by_number = {}
            if results is not None and not results.empty:
                for row in results.itertuples():
                    abbr = getattr(row, "Abbreviation", None)
                    if pd.notna(abbr):
                        result_by_abbr[str(abbr)] = row

                    driver_number = getattr(row, "DriverNumber", None)
                    if pd.notna(driver_number):
                        result_by_number[str(driver_number)] = row

            drivers = [
                self._build_driver_info(
                    row=row,
                    has_driver_number=has_driver_number,
                    result_by_abbr=result_by_abbr,
                    result_by_number=result_by_number,
                )
                for row in driver_team.itertuples(index=False)
            ]
            return {"drivers": drivers}
        except Exception as e:
            logger.error(f"Error getting drivers for {event_name} {session_name}: {e}")
            return {"drivers": []}

    def _build_driver_info(
        self,
        row,
        has_driver_number: bool,
        result_by_abbr: Dict[str, object],
        result_by_number: Dict[str, object],
    ) -> Dict[str, str]:
        driver = _scalar_to_json_primitive_or_none(row.Driver)
        team = _scalar_to_json_primitive_or_none(row.Team)
        driver_number = _scalar_to_json_primitive_or_none(
            row.DriverNumber if has_driver_number else "None"
        )

        result_row = result_by_abbr.get(str(driver))
        if result_row is None and driver_number != "None":
            result_row = result_by_number.get(str(driver_number))

        first_name = "None"
        last_name = "None"
        team_color = "None"
        headshot_url = "None"

        if result_row is not None:
            first_name = _scalar_to_json_primitive_or_none(
                getattr(result_row, "FirstName", "None")
            )
            last_name = _scalar_to_json_primitive_or_none(
                getattr(result_row, "LastName", "None")
            )
            team_color = _scalar_to_json_primitive_or_none(
                getattr(result_row, "TeamColor", "None")
            )
            headshot_url = _scalar_to_json_primitive_or_none(
                getattr(
                    result_row,
                    "HeadshotUrl",
                    getattr(result_row, "HeadShotUrl", "None"),
                )
            )

        return {
            "driver": driver,
            "team": team,
            "dn": driver_number,
            "fn": first_name,
            "ln": last_name,
            "tc": team_color,
            "url": headshot_url,
        }

    def laps_data(
        self,
        driver: str,
        f1session: fastf1.core.Session,
        driver_laps: pd.DataFrame = None,
        session_weather_df: pd.DataFrame = None,
        session_name: Optional[str] = None,
    ) -> Dict[str, list]:
        try:
            if driver_laps is None:
                driver_laps = f1session.laps.pick_drivers(driver)

            session_name = getattr(f1session, "name", None) or session_name

            lap_weather = _lap_weather_to_column_lists(
                driver_laps,
                session_weather_df.reindex(driver_laps.index)
                if session_weather_df is not None
                else None,
            )
            quali_segments = _laps_to_quali_segment(
                driver, driver_laps, f1session, session_name
            )

            return {
                "time": _td_col_to_seconds(driver_laps["LapTime"]),
                "lap": _col_to_list_int_or_none(driver_laps["LapNumber"]),
                "compound": _col_to_list_str_or_none(driver_laps["Compound"]),
                "stint": _col_to_list_int_or_none(driver_laps["Stint"]),
                "s1": _td_col_to_seconds(driver_laps["Sector1Time"]),
                "s2": _td_col_to_seconds(driver_laps["Sector2Time"]),
                "s3": _td_col_to_seconds(driver_laps["Sector3Time"]),
                "life": _col_to_list_int_or_none(driver_laps["TyreLife"]),
                "pos": _col_to_list_int_or_none(driver_laps["Position"]),
                "status": _col_to_list_str_or_none(driver_laps["TrackStatus"]),
                "pb": _col_to_list_bool_or_none(driver_laps["IsPersonalBest"]),
                "sesT": _td_col_to_seconds(driver_laps["Time"]),
                "drv": _col_to_list_str_or_none(driver_laps["Driver"]),
                "dNum": _col_to_list_str_or_none(driver_laps["DriverNumber"]),
                "pout": _td_col_to_seconds(driver_laps["PitOutTime"]),
                "pin": _td_col_to_seconds(driver_laps["PitInTime"]),
                "s1T": _td_col_to_seconds(driver_laps["Sector1SessionTime"]),
                "s2T": _td_col_to_seconds(driver_laps["Sector2SessionTime"]),
                "s3T": _td_col_to_seconds(driver_laps["Sector3SessionTime"]),
                "vi1": _array_to_list_float_or_none(driver_laps["SpeedI1"].to_numpy()),
                "vi2": _array_to_list_float_or_none(driver_laps["SpeedI2"].to_numpy()),
                "vfl": _array_to_list_float_or_none(driver_laps["SpeedFL"].to_numpy()),
                "vst": _array_to_list_float_or_none(driver_laps["SpeedST"].to_numpy()),
                "fresh": _col_to_list_bool_or_none(driver_laps["FreshTyre"]),
                "team": _col_to_list_str_or_none(driver_laps["Team"]),
                "lST": _td_col_to_seconds(driver_laps["LapStartTime"]),
                "lSD": _col_to_list_str_or_none(driver_laps["LapStartDate"]),
                "del": _col_to_list_bool_or_none(driver_laps["Deleted"]),
                "delR": _col_to_list_str_or_none(driver_laps["DeletedReason"]),
                "ff1G": _col_to_list_bool_or_none(driver_laps["FastF1Generated"]),
                "iacc": _col_to_list_bool_or_none(driver_laps["IsAccurate"]),
                "qs": quali_segments,
                **lap_weather,
            }
        except Exception as e:
            logger.error(f"Error getting lap data for {driver}: {e}")
            return {k: [] for k in _LAPTIMES_KEYS}

    def get_circuit_info(
        self,
        event_name: str,
        session_name: str,
        fast: Optional[FastLapTelemetry] = None,
    ) -> Optional[Dict]:
        cache_key = f"{self.year}-{event_name}-{session_name}"
        if cache_key in self._circuit_cache:
            return self._circuit_cache[cache_key]

        try:
            f1session = self.get_session(event_name, session_name)
            circuit_key = f1session.session_info["Meeting"]["Circuit"]["Key"]
            section_rows = _load_circuit_sections(event_name)
            reference_lap_distance = _get_reference_lap_distance(f1session, fast)
            mv_payload = get_mv_circuit_payload(f1session)

            try:
                circuit_info = f1session.get_circuit_info()
                corners = circuit_info.corners
                result = {
                    "CornerNumber": _series_to_json_list(corners["Number"]),
                    "X": _series_to_json_list(corners["X"]),
                    "Y": _series_to_json_list(corners["Y"]),
                    "Angle": _series_to_json_list(corners["Angle"]),
                    "Distance": _series_to_json_list(corners["Distance"]),
                    "Rotation": _scalar_to_json_primitive_or_none(
                        circuit_info.rotation
                    ),
                }
                _add_sections_to_corner_info(
                    result, section_rows, reference_lap_distance
                )
                result.update(build_circuit_details(mv_payload, circuit_info))
                self._circuit_cache[cache_key] = result
                return result
            except (AttributeError, KeyError):
                circuit_df, rotation = self._get_circuit_info_from_api(circuit_key)
                if circuit_df is not None:
                    result = {
                        "CornerNumber": _series_to_json_list(circuit_df["Number"]),
                        "X": _series_to_json_list(circuit_df["X"]),
                        "Y": _series_to_json_list(circuit_df["Y"]),
                        "Angle": _series_to_json_list(circuit_df["Angle"]),
                        "Distance": _series_to_json_list(circuit_df["Distance"] / 10),
                        "Rotation": _scalar_to_json_primitive_or_none(rotation),
                    }
                    _add_sections_to_corner_info(
                        result, section_rows, reference_lap_distance
                    )
                    result.update(build_circuit_details(mv_payload))
                    self._circuit_cache[cache_key] = result
                    return result

            logger.warning(f"Could not get corner data for {event_name} {session_name}")
            return None
        except Exception as e:
            logger.error(
                f"Error getting circuit info for {event_name} {session_name}: {e}"
            )
            return None

    def _get_circuit_info_from_api(
        self, circuit_key: int
    ) -> Tuple[Optional[pd.DataFrame], float]:
        url = f"{PROTO}://{HOST}/api/v1/circuits/{circuit_key}/{self.year}"
        try:
            response = requests.get(url, headers=HEADERS)
            if response.status_code != 200:
                logger.debug(f"[{response.status_code}] {response.content.decode()}")
                return None, 0.0

            data = response.json()
            rotation = float(data.get("rotation", 0.0))

            rows = [
                (
                    float(e.get("trackPosition", {}).get("x", 0.0)),
                    float(e.get("trackPosition", {}).get("y", 0.0)),
                    int(e.get("number", 0)),
                    str(e.get("letter", "")),
                    float(e.get("angle", 0.0)),
                    float(e.get("length", 0.0)),
                )
                for e in data["corners"]
            ]

            return (
                pd.DataFrame(
                    rows, columns=["X", "Y", "Number", "Letter", "Angle", "Distance"]
                ),
                rotation,
            )
        except Exception as e:
            logger.error(f"Error fetching circuit data from API: {e}")
            return None, 0.0

    def _process_single_lap(
        self,
        driver: str,
        lap_number: int,
        driver_dir: str,
        driver_laps: pd.DataFrame,
        event_name: str,
        session_name: str,
        fast: Optional[FastLapTelemetry] = None,
    ) -> bool:
        file_path = f"{driver_dir}/{lap_number}_tel.json"
        try:
            selected = driver_laps[driver_laps.LapNumber == lap_number]
            if selected.empty:
                logger.warning(
                    f"No data for {driver} lap {lap_number} in {event_name} {session_name}"
                )
                return False

            arrays = None
            if fast is not None and len(selected) == 1:
                lap = selected.iloc[0]
                arrays = fast.lap_arrays(
                    lap["DriverNumber"], lap["LapStartTime"], lap["Time"]
                )
            if arrays is None:
                # Not a plain single lap (or unusual data): use FastF1.
                arrays = telemetry_frame_to_arrays(selected.get_telemetry())
            data_key = f"{self.year}-{event_name}-{session_name}-{driver}-{lap_number}"
            tel_data = _process_telemetry_to_dict(arrays, data_key)
            _write_json(file_path, tel_data)
            return True
        except Exception as e:
            logger.error(f"Error processing lap {lap_number} for {driver}: {e}")
            return False

    @staticmethod
    def _merge_driver_laptimes(
        merged: Optional[Dict[str, list]],
        laptimes: Dict[str, list],
        offset: int,
        total_laps: int,
    ) -> Tuple[Dict[str, list], int]:
        """Copy one driver's column arrays into a preallocated session merge."""
        n = len(laptimes["lap"])
        if merged is None:
            merged = {key: [None] * total_laps for key in _LAPTIMES_KEYS}

        end = offset + n
        for key in _LAPTIMES_KEYS:
            merged[key][offset:end] = laptimes[key]
        return merged, end

    def process_driver(
        self,
        event_name: str,
        session_name: str,
        driver: str,
        base_dir: str,
        f1session: fastf1.core.Session = None,
        session_weather_df: pd.DataFrame = None,
        fast: Optional[FastLapTelemetry] = None,
    ) -> Optional[Dict[str, list]]:
        driver_dir = f"{base_dir}/{driver}"
        os.makedirs(driver_dir, exist_ok=True)

        try:
            if f1session is None:
                f1session = self.get_session(
                    event_name, session_name, load_telemetry=True
                )

            driver_laps = f1session.laps.pick_drivers(driver)
            driver_laps = driver_laps.assign(
                LapNumber=driver_laps["LapNumber"].astype(int)
            )

            laptimes = self.laps_data(
                driver, f1session, driver_laps, session_weather_df, session_name
            )
            _write_json(f"{driver_dir}/laptimes.json", laptimes)

            lap_numbers = driver_laps["LapNumber"].tolist()

            existing = (
                set(os.listdir(driver_dir)) if os.path.isdir(driver_dir) else set()
            )

            for lap_number in lap_numbers:
                fname = f"{lap_number}_tel.json"
                if fname in existing:
                    continue
                self._process_single_lap(
                    driver,
                    lap_number,
                    driver_dir,
                    driver_laps,
                    event_name,
                    session_name,
                    fast,
                )

            return laptimes

        except Exception as e:
            logger.error(f"Error processing driver {driver}: {e}")
            return None

    def process_event_session(self, event_name: str, session_name: str) -> None:
        label = f"{event_name} - {session_name}"
        logger.info(f"Processing {label}")

        base_dir = f"{event_name}/{session_name}"
        os.makedirs(base_dir, exist_ok=True)

        try:
            f1session = self.get_session(event_name, session_name, load_telemetry=True)

            weather_data = _session_weather_to_column_lists(f1session.weather_data)
            _write_json(f"{base_dir}/weather.json", weather_data)

            session_control_messages = _session_rcm_to_column_lists(
                f1session.race_control_messages
            )
            _write_json(f"{base_dir}/rcm.json", session_control_messages)

            _write_json(f"{base_dir}/session_info.json", build_session_info(f1session))

            drivers_info = self.session_drivers(event_name, session_name, f1session)
            _write_json(f"{base_dir}/drivers.json", drivers_info)

            # Numpy re-implementation of Laps.get_telemetry(); built once per
            # session (after the retired-on-track lap fix) and shared by all
            # driver workers. None -> FastF1's implementation is used.
            fast = FastLapTelemetry(f1session)
            if not fast.enabled:
                fast = None

            corner_info = self.get_circuit_info(event_name, session_name, fast)
            if corner_info:
                _write_json(f"{base_dir}/corners.json", corner_info)

            # Alphabetical order matches session_laptimes concatenation order.
            drivers = sorted(d["driver"] for d in drivers_info.get("drivers", []))

            if not drivers:
                logger.warning(f"No drivers found for {label}")
                return

            session_weather_df = None
            if hasattr(f1session.laps, "get_weather_data"):
                try:
                    session_weather_df = f1session.laps.get_weather_data()
                    # one row per lap in session-laps order: align it with the laps' index so
                    # each driver gets their own laps' weather (not the first driver's rows)
                    session_weather_df.index = f1session.laps.index
                except Exception:
                    pass

            # Pre-count laps so session_laptimes can be allocated once.
            driver_set = set(drivers)
            lap_drivers = f1session.laps["Driver"]
            total_laps = int(lap_drivers.isin(driver_set).sum())

            session_laptimes: Optional[Dict[str, list]] = None
            offset = 0
            merged_drivers = 0
            total_drivers = len(drivers)

            # Drivers are independent: process them in forked workers that
            # share the loaded session. Results come back in driver order.
            global _DRIVER_JOB_STATE
            _DRIVER_JOB_STATE = {
                "extractor": self,
                "event_name": event_name,
                "session_name": session_name,
                "base_dir": base_dir,
                "f1session": f1session,
                "session_weather_df": session_weather_df,
                "fast": fast,
            }
            jobs = [(i, total_drivers, driver) for i, driver in enumerate(drivers, 1)]
            workers = min(len(jobs), default_workers())
            drivers_start = time.time()
            try:
                results = fork_map(_driver_job, jobs, workers)
            except Exception as e:
                logger.warning(
                    f"Parallel driver processing failed ({e!r}); "
                    "continuing sequentially"
                )
                results = [_driver_job(job) for job in jobs]
            finally:
                _DRIVER_JOB_STATE = None
            logger.info(
                f"{label}: processed {total_drivers} drivers in "
                f"{time.time() - drivers_start:.1f}s with {workers} worker(s)"
            )

            for laptimes in results:
                if laptimes is None:
                    continue
                n = len(laptimes["lap"])
                if n == 0:
                    continue
                session_laptimes, offset = self._merge_driver_laptimes(
                    session_laptimes, laptimes, offset, total_laps
                )
                merged_drivers += 1

            if session_laptimes is None or offset == 0:
                logger.warning(f"No driver laptimes to merge for {label}")
            else:
                # Trim if any drivers were skipped after the pre-count.
                if offset != total_laps:
                    for key in _LAPTIMES_KEYS:
                        del session_laptimes[key][offset:]
                out_path = f"{base_dir}/session_laptimes.json"
                _write_json(out_path, session_laptimes)
                logger.info(
                    f"{label}: wrote {out_path} "
                    f"({merged_drivers} drivers, {offset} total laps)"
                )
        except Exception as e:
            logger.error(f"Error processing {label}: {e}")

    def process_all(self) -> None:
        logger.info(f"Starting season session extraction for {self.year}")
        start_time = time.time()

        if not TARGET_EVENT_NAMES:
            logger.warning("No TARGET_EVENT_NAMES configured — nothing to extract.")
            return

        sessions = [s for s in TARGET_SESSIONS if isinstance(s, str) and s.strip()]
        if not sessions:
            logger.warning("No TARGET_SESSIONS configured — nothing to extract.")
            return

        for event_name in TARGET_EVENT_NAMES:
            logger.info(f"Processing {event_name} ({', '.join(sessions)})")
            for session_name in sessions:
                try:
                    self.process_event_session(event_name, session_name)
                except Exception as e:
                    logger.error(f"Failed {event_name} {session_name}: {e}")
                check_memory_usage(
                    session_cache=self._session_cache,
                    circuit_cache=self._circuit_cache,
                )

        elapsed = time.time() - start_time
        logger.info(f"Season session extraction completed in {elapsed:.2f} seconds")


# ======================================================================
# Data Availability
# ======================================================================


def is_session_data_available(
    year: int,
    events: Optional[List[str]] = None,
    sessions: Optional[List[str]] = None,
) -> bool:
    """Check if data is available for the first specified event/session pair."""
    try:
        if events is None:
            events = list(TARGET_EVENT_NAMES)
        if sessions is None:
            sessions = list(TARGET_SESSIONS)

        if not events or not sessions:
            logger.warning("No events or sessions specified to check")
            return False

        event = events[0]
        session = sessions[0]

        logger.info(f"Checking data availability for {year} {event} {session}...")

        logger.info("FastF1 cache disabled for availability check")
        with fastf1.Cache.disabled():
            f1session = fastf1.get_session(year, event, session)
            f1session.load(telemetry=False, weather=False, messages=False)
        logger.info("FastF1 cache state restored after availability check")

        if f1session.laps.empty:
            logger.info(f"No lap data available yet for {year} {event} {session}")
            return False

        if "Driver" not in f1session.laps.columns:
            logger.info(f"No driver data available yet for {year} {event} {session}")
            return False

        if len(f1session.laps["Driver"].dropna().unique()) == 0:
            logger.info(f"No driver data available yet for {year} {event} {session}")
            return False

        logger.info(f"Data is available for {year} {event} {session}")
        return True

    except Exception as e:
        logger.info(f"Data not yet available: {str(e)}")
        return False


def main():
    try:
        year = DEFAULT_YEAR

        os.makedirs("cache", exist_ok=True)
        fastf1.Cache.enable_cache("cache")
        logger.info("FastF1 cache enabled at cache")
        # Vectorised, forked parsers for the CarData.z / Position.z streams.
        install_fast_api_parsers()

        extractor = SeasonSessionExtractor(year=year)
        max_attempts = 720
        wait_time = 30
        attempt = 0

        logger.info(f"Starting to wait for {year} season session data...")

        while attempt < max_attempts:
            if is_session_data_available(year):
                logger.info(
                    f"Data is available for {year} season sessions. "
                    "Starting extraction..."
                )
                extractor.process_all()
                break
            else:
                attempt += 1
                logger.info(
                    f"Data not yet available. Waiting {wait_time}s "
                    f"before retry ({attempt}/{max_attempts})..."
                )
                time.sleep(wait_time)
                gc.collect()

        if attempt >= max_attempts:
            logger.error("Exceeded maximum wait time. Exiting.")

    except Exception as e:
        logger.error(f"Error in main function: {e}")
        raise


if __name__ == "__main__":
    main()
