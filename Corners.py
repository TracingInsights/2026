"""
Corners Backfill
================
Rebuilds {event}/{session}/corners.json in a season repository exactly as the
extraction scripts write it (R.py get_circuit_info), without loading a FastF1
session or needing an F1 account:

- corner, marshal light and marshal sector geometry from the MultiViewer API
  (the request FastF1's get_circuit_info makes), as FastF1 parses it;
- their distances matched against the fastest lap's telemetry as FastF1's
  CircuitInfo.add_marker_distance does: the Distance of the position sample
  (``Source == "pos"``) nearest to each marker. The repository's telemetry
  is that lap's merged telemetry; its raw position samples are the ones with
  whole-number x/y (merged car samples carry interpolated positions);
- the section breakdown from sections/ (percentages of the fastest lap's
  total distance), chosen by circuit and layout era (SECTIONS_BY_CIRCUIT);
- the extra MultiViewer fields (utils.build_circuit_details).

The fastest lap is FastF1's pick_fastest(): the quickest personal-best lap.
A session without usable telemetry for it uses the fastest lap of another
session of the same event (Qualifying first; same circuit, only the reference
lap differs); without any, the MultiViewer distances are kept and the section
distances are None.

A file already in the current layout keeps every field (MultiViewer's pit loss
values, for one, change over time) and only gets its section fields added or
corrected; --full rebuilds it too. Older-layout files (CornerNumber, X, Y,
Angle, Distance and Rotation only) and missing files are built in full. A file
is only written when its content changes.

The repository can be this checkout or a partial clone of another season
(git clone --depth 1 --filter=blob:none --sparse ...); the files read are
fetched in batches. Changed files are staged.

--v2 (opt-in; run it only with MultiViewer's written permission to use its v2
circuit API) also fetches /api/v2/circuits/<key>/<year> (with the API's terms
header) and writes the optional map-layer fields the live track map reads
(TracingInsights site, src/lib/live-timing/panels/track-map/features.ts):

    PitLaneX, PitLaneY                         pit-lane polyline
    SectorX, SectorY                           timing-sector (S1/S2/S3) boundary markers
    DrsZoneNumber, DrsZoneStartX/Y, DrsZoneEndX/Y, DrsDetectionX/Y
    OvertakeDetectionX/Y, OvertakeActivationX/Y
    StraightModeZoneNumber, StraightModeStartX/Y, StraightModeEndX/Y

in the file's own track frame (1/10 m). The v2 inner shapes are not
documented, so the mapper (v2_features) is defensive: it accepts the
marker / zone shapes it knows, logs anything else it sees, and drops a group
whose points do not sit beside the file's TrackX/TrackY outline. A failed or
odd v2 response leaves the file's existing fields untouched; a run without
--v2 keeps them as they are (--full included). Every other field is still
built from the v1 API exactly as before.

Usage:
    python Corners.py                                   # this season, this checkout
    python Corners.py --year 2022 --repo ../2022
    python Corners.py --year 2022 --repo ../2022 "Monaco Grand Prix"
    python Corners.py --full ...                        # rebuild current-layout files too
    python Corners.py --v2 --dry-run                    # log what v2 would add, write nothing
    python Corners.py --v2                              # add / refresh the v2 map-layer fields
"""

import argparse
import logging
import os
import re
import subprocess
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import orjson
import requests

from utils import build_circuit_details

DEFAULT_YEAR = 2026
SECTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sections")
MV_URL = "https://api.multiviewer.app/api/v1/circuits/{key}/{year}"
HEADERS = {"User-Agent": "FastF1/"}
MV_V2_URL = "https://api.multiviewer.app/api/v2/circuits/{key}/{year}"
V2_HEADERS = {**HEADERS, "x-mv-api-terms-accepted": "true"}
# MultiViewer serves Mugello under its own key.
V2_KEY_BY_SHORT_NAME = {"Mugello": 146}
VALID_SECTION_TYPES = {"Straight", "Low", "Medium", "High"}

# MultiViewer circuit key -> sections/ file by layout era: (last season, file)
# pairs in season order, the last one open-ended. Circuits whose layout
# changed have a "-2018" file for the seasons before the change (Albert Park
# 2022, Catalunya and Marina Bay 2023, Yas Marina 2021). Circuits without a
# file (Istanbul, Portimão, Nürburgring, Mugello, the Sakhir outer track, Las
# Vegas, Kuala Lumpur, Madring) get no sections.
SECTIONS_BY_CIRCUIT: Dict[int, List[Tuple[Optional[int], str]]] = {
    2: [(None, "silverstone")],
    4: [(None, "hungary")],
    6: [(None, "emilia")],
    7: [(None, "circuit-de-spa-francorchamps")],
    9: [(None, "circuit-of-the-americas")],
    10: [(2021, "albert-park-circuit-2018"), (None, "albert-park-circuit")],
    14: [(None, "interlagos-circuit")],
    15: [(2022, "circuit-de-barcelona-catalunya-2018"), (None, "circuit-de-barcelona-catalunya")],
    19: [(None, "red-bull-ring")],
    22: [(None, "circuit-de-monaco")],
    23: [(None, "canada")],
    28: [(None, "circuit-paul-ricard")],
    34: [(None, "hockenheimring")],
    39: [(None, "monza")],
    46: [(None, "suzuka-circuit")],
    49: [(None, "shanghai-international-circuit")],
    55: [(None, "circuit-zandvoort")],
    61: [(2022, "marina-bay-street-circuit-2018"), (None, "marina-bay-street-circuit")],
    63: [(None, "bahrain-international-circuit")],
    65: [(None, "autodrome-hermanos-rodriguez")],
    70: [(2020, "yas-marina-circuit-2018"), (None, "yas-marina-circuit")],
    79: [(None, "sochi-autodrom")],
    144: [(None, "baku-city-circuit")],
    149: [(None, "jeddah-corniche-circuit")],
    150: [(None, "lusail-international-circuit")],
    151: [(None, "miami-international-autodrome")],
}
# Keys MultiViewer shares between circuits: the short name decides.
SECTIONS_SHORT_NAME = {149: "Jeddah"}

# Sessions whose fastest lap stands in for a session without usable telemetry.
REFERENCE_SESSION_ORDER = [
    "Qualifying", "Race", "Sprint", "Sprint Qualifying", "Sprint Shootout",
    "Practice 3", "Practice 2", "Practice 1",
]

_SESSION_FILE_RE = re.compile(r"^([^/]+)/([^/]+)/([^/]+\.json)$")
_DRIVER_FILE_RE = re.compile(r"^([^/]+)/([^/]+)/([^/]+)/([^/]+)$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("corners_backfill")


# -- repository access ------------------------------------------------------------


class Repo:
    """Tracked files of a checkout or partial clone, read in batches."""

    def __init__(self, path: str):
        self.path = path
        self.oids: Dict[str, str] = {}
        out = self._git("ls-tree", "-r", "-z", "HEAD")
        for rec in out.decode().split("\0"):
            if rec:
                meta, name = rec.split("\t", 1)
                self.oids[name] = meta.split()[2]

    def _git(self, *args: str, stdin: Optional[bytes] = None) -> bytes:
        return subprocess.run(
            ["git", "-C", self.path, *args], input=stdin, capture_output=True, check=True
        ).stdout

    def read_many(self, paths: List[str]) -> Dict[str, bytes]:
        """Committed contents of ``paths`` (fetching missing blobs in one request)."""
        wanted = {p: self.oids[p] for p in paths if p in self.oids}
        if not wanted:
            return {}
        oids = sorted(set(wanted.values()))
        missing = self._git(
            "cat-file", "--batch-check", stdin="\n".join(oids).encode()
        ).decode().splitlines()
        absent = [line.split()[0] for line in missing if line.endswith(" missing")]
        if absent:
            self._git(
                "-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "--no-tags",
                "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none",
                "--stdin", "origin", stdin="\n".join(absent).encode(),
            )
        raw = self._git("cat-file", "--batch", stdin="\n".join(oids).encode())
        blobs, pos = {}, 0
        while pos < len(raw):
            end = raw.index(b"\n", pos)
            oid, _, size = raw[pos:end].decode().split()
            blobs[oid] = raw[end + 1 : end + 1 + int(size)]
            pos = end + 1 + int(size) + 1
        return {p: blobs[o] for p, o in wanted.items()}


# -- sections ---------------------------------------------------------------------


def sections_file(circuit_key: Optional[int], short_name: str, year: int) -> Optional[str]:
    eras = SECTIONS_BY_CIRCUIT.get(circuit_key) if circuit_key is not None else None
    if not eras:
        return None
    expected = SECTIONS_SHORT_NAME.get(circuit_key)
    if expected is not None and short_name != expected:
        return None
    for last_season, stem in eras:
        if last_season is None or year <= last_season:
            return stem
    return None


def load_sections(stem: Optional[str]) -> Optional[List[Tuple[str, float, float]]]:
    """Section rows of sections/<stem>.json, validated as R.py does."""
    if stem is None:
        return None
    with open(os.path.join(SECTIONS_DIR, f"{stem}.json"), "rb") as f:
        raw = orjson.loads(f.read())
    rows = []
    for entry in raw:
        if isinstance(entry, dict):
            section_type = entry.get("Type") or entry.get("type")
            start = entry.get("StartPercent", entry.get("start"))
            end = entry.get("EndPercent", entry.get("end"))
        else:
            section_type, start, end = entry[0], entry[1], entry[2]
        section_type = str(section_type).strip().capitalize()
        start, end = float(start), float(end)
        if section_type not in VALID_SECTION_TYPES or not 0.0 <= start < end <= 100.0:
            raise ValueError(f"invalid section row {entry!r} in {stem}.json")
        rows.append((section_type, start, end))
    return rows


def _section_for_distance(distance, section_rows, reference_lap_distance) -> Optional[str]:
    if not section_rows or reference_lap_distance is None:
        return None
    if distance is None or isinstance(distance, str):
        return None
    percent = float(distance) / reference_lap_distance * 100.0
    if percent != percent:
        return None
    for index, (section_type, start, end) in enumerate(section_rows):
        if start <= percent < end:
            return section_type
        if index == len(section_rows) - 1 and percent >= end:
            return section_type
    return None


def add_sections(corner_info: Dict, section_rows, reference_lap_distance) -> None:
    """R.py's _add_sections_to_corner_info."""
    section_rows = section_rows or []
    corner_info["Section"] = [
        _section_for_distance(d, section_rows, reference_lap_distance)
        for d in corner_info.get("Distance") or []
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


# -- reference lap ------------------------------------------------------------------


def fastest_lap(laps: Dict) -> Optional[Tuple[str, int]]:
    """FastF1's pick_fastest(): ``(driver, lap)`` of the quickest personal-best lap."""
    best = None
    for drv, lap, lap_time, pb in zip(
        laps.get("drv") or [], laps.get("lap") or [], laps.get("time") or [], laps.get("pb") or []
    ):
        if pb is not True or isinstance(lap_time, bool) or not isinstance(lap_time, (int, float)):
            continue
        if best is None or lap_time < best[2]:
            best = (drv, int(lap), lap_time)
    return None if best is None else (best[0], best[1])


def reference_samples(tel_payload: Dict):
    """``(position samples [x, y, distance] or None, total lap distance or None)``.

    The total distance (the section reference) needs no positions.
    """
    tel = tel_payload.get("tel") or {}

    def column(name):
        return np.array(
            [v if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
             for v in tel.get(name) or []],
            dtype=float,
        )

    x, y, d = column("x"), column("y"), column("distance")
    if not len(d) or np.isnan(d).all():
        return None, None
    total = float(np.nanmax(d))
    total = total if total > 0 else None
    if len(x) != len(d) or len(y) != len(d):
        return None, total
    valid = ~(np.isnan(x) | np.isnan(y) | np.isnan(d))
    pos = valid & (np.mod(x, 1) == 0) & (np.mod(y, 1) == 0)
    if not pos.any():
        return None, total
    return np.column_stack([x[pos], y[pos], d[pos]]), total


def marker_distances(entries: List[Dict], samples) -> List[Optional[float]]:
    """FastF1's add_marker_distance for one marker table."""
    out = []
    for entry in entries:
        pos = entry.get("trackPosition") or {}
        mx, my = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
        err = (samples[:, 0] - mx) ** 2 + (samples[:, 1] - my) ** 2
        out.append(float(samples[int(np.argmin(err)), 2]))
    return out


# -- MultiViewer --------------------------------------------------------------------

_MV_CACHE: Dict[Tuple[int, int], Optional[Dict]] = {}


def mv_circuit(circuit_key: int, year: int) -> Optional[Dict]:
    key = (circuit_key, year)
    if key not in _MV_CACHE:
        response = requests.get(
            MV_URL.format(key=circuit_key, year=year), headers=HEADERS, timeout=30
        )
        _MV_CACHE[key] = response.json() if response.status_code == 200 else None
    return _MV_CACHE[key]


# -- MultiViewer v2 map layers (--v2) -------------------------------------------------

_MV_V2_CACHE: Dict[Tuple[int, int], Optional[Dict]] = {}

# Every field --v2 writes (a refresh replaces all of them together).
V2_KEYS = (
    "PitLaneX", "PitLaneY",
    "SectorX", "SectorY",
    "DrsZoneNumber", "DrsZoneStartX", "DrsZoneStartY", "DrsZoneEndX", "DrsZoneEndY",
    "DrsDetectionX", "DrsDetectionY",
    "OvertakeDetectionX", "OvertakeDetectionY",
    "OvertakeActivationX", "OvertakeActivationY",
    "StraightModeZoneNumber",
    "StraightModeStartX", "StraightModeStartY", "StraightModeEndX", "StraightModeEndY",
    "StraightModeLowGripZoneNumber",
    "StraightModeLowGripStartX", "StraightModeLowGripStartY", "StraightModeLowGripEndX", "StraightModeLowGripEndY",
)
# Furthest a feature point may sit from the file's outline (1/10 m), as the site checks.
V2_SNAP = 600
V2_PIT_SNAP = 2500
# v2 feature -> the corners.json fields it writes (an unrecognised feature keeps the file's own).
V2_GROUP_KEYS = {
    "pitLane": ("PitLaneX", "PitLaneY"),
    "sectors": ("SectorX", "SectorY"),
    "drs": (
        "DrsZoneNumber", "DrsZoneStartX", "DrsZoneStartY", "DrsZoneEndX", "DrsZoneEndY",
        "DrsDetectionX", "DrsDetectionY",
    ),
    "overtakeMode": (
        "OvertakeDetectionX", "OvertakeDetectionY", "OvertakeActivationX", "OvertakeActivationY",
    ),
    "straightModeZones": (
        "StraightModeZoneNumber",
        "StraightModeStartX", "StraightModeStartY", "StraightModeEndX", "StraightModeEndY",
        "StraightModeLowGripZoneNumber",
        "StraightModeLowGripStartX", "StraightModeLowGripStartY", "StraightModeLowGripEndX", "StraightModeLowGripEndY",
    ),
}
_KNOWN_FEATURES = {
    "corners", "marshalSectors", "marshalLights", "speedTrap",
    "sectors", "pitLane", "drs", "overtakeMode", "straightModeZones",
}


def mv_circuit_v2(circuit_key: int, year: int) -> Optional[Dict]:
    """The v2 circuit payload, or None on any failure (never raises)."""
    key = (circuit_key, year)
    if key not in _MV_V2_CACHE:
        payload = None
        try:
            response = requests.get(
                MV_V2_URL.format(key=circuit_key, year=year), headers=V2_HEADERS, timeout=30
            )
            if response.status_code == 200:
                data = response.json()
                payload = data if isinstance(data, dict) else None
        except (requests.RequestException, ValueError) as error:
            logger.info(f"  v2 {circuit_key}/{year}: {error}")
        _MV_V2_CACHE[key] = payload
    return _MV_V2_CACHE[key]


def _num(value) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def _path(value) -> Optional[List[Tuple[float, float]]]:
    """``{x: [...], y: [...]}`` or a list of point-likes → points, None otherwise."""
    if isinstance(value, dict):
        xs, ys = value.get("x"), value.get("y")
        if isinstance(xs, list) and isinstance(ys, list) and len(xs) == len(ys):
            pts = [(_num(a), _num(b)) for a, b in zip(xs, ys)]
            if pts and all(a is not None and b is not None for a, b in pts):
                return pts  # type: ignore[return-value]
        for inner in ("trackPath", "path", "points"):
            if inner in value:
                return _path(value[inner])
        return None
    if isinstance(value, list):
        pts = [_xy(item) for item in value]
        if pts and all(p is not None for p in pts):
            return pts  # type: ignore[return-value]
    return None


def _point_at_length(track: Optional[List[Tuple[float, float]]], length) -> Optional[Tuple[float, float]]:
    """The point ``length`` (1/10 m) along the v2 track path, wrapping."""
    length = _num(length)
    if not track or length is None or len(track) < 2:
        return None
    seg = [
        ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        for (x0, y0), (x1, y1) in zip(track, track[1:] + track[:1])
    ]
    total = sum(seg)
    if total <= 0:
        return None
    t = length % total
    for i, d in enumerate(seg):
        if t <= d or i == len(seg) - 1:
            (x0, y0), (x1, y1) = track[i], track[(i + 1) % len(track)]
            f = t / d if d > 0 else 0.0
            return (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f)
        t -= d
    return None


def _xy(item, track=None) -> Optional[Tuple[float, float]]:
    """A marker: ``{trackPosition: {x, y}}``, ``{x, y}``, ``[x, y]`` or ``{length}`` on the track path."""
    if isinstance(item, (list, tuple)) and len(item) == 2:
        x, y = _num(item[0]), _num(item[1])
        return (x, y) if x is not None and y is not None else None
    if not isinstance(item, dict):
        return None
    for key in ("trackPosition", "position", "point"):
        if isinstance(item.get(key), dict):
            found = _xy(item[key], track)
            if found:
                return found
    x, y = _num(item.get("x")), _num(item.get("y"))
    if x is not None and y is not None:
        return (x, y)
    if "length" in item:
        return _point_at_length(track, item.get("length"))
    return None


def _items(value) -> list:
    """A list as given, a dict's values in key order, or a single marker as a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        if _xy(value) is not None:
            return [value]
        return [value[k] for k in sorted(value, key=str)]
    return []


_ZONE_ENDS = (
    ("start", "end"),
    ("startTrackPosition", "endTrackPosition"),
    ("startPosition", "endPosition"),
    ("from", "to"),
    ("startLength", "endLength"),
    ("activation", "deactivation"),  # v2 straight-mode zones (2026)
)


def _zone(item, track) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if not isinstance(item, dict):
        return None
    for a, b in _ZONE_ENDS:
        if a in item and b in item:
            ends = []
            for value in (item[a], item[b]):
                point = _xy(value, track)
                if point is None and _num(value) is not None:
                    point = _point_at_length(track, value)  # a bare length along the path
                ends.append(point)
            if ends[0] is not None and ends[1] is not None:
                return ends[0], ends[1]
    return None


def _zone_number(item, index: int) -> int:
    number = _num(item.get("number")) if isinstance(item, dict) else None
    return int(number) if number is not None and number == int(number) and number > 0 else index + 1


def v2_features(payload: Optional[Dict]) -> Tuple[Optional[Dict[str, list]], List[str], set]:
    """MultiViewer v2 ``features`` → (corners.json v2 fields, notes, unrecognised groups).

    Pure: no I/O. The fields are None when the payload has no ``features``
    object at all (nothing to go on). A feature whose shape is not
    recognised is left out, noted and listed in the third value (its
    ``V2_GROUP_KEYS`` name), never guessed.
    """
    notes: List[str] = []
    out: Dict[str, list] = {}
    failed: set = set()
    if not isinstance(payload, dict):
        return None, ["no payload"], failed
    features = payload.get("features")
    if not isinstance(features, dict):
        return None, [f"no features object (top-level keys: {sorted(payload)})"], failed
    track = _path(payload.get("trackPath"))
    unknown = sorted(set(features) - _KNOWN_FEATURES)
    if unknown:
        notes.append(f"unrecognised features: {unknown}")

    if "pitLane" in features:
        pit = _path(features["pitLane"])
        if pit and len(pit) >= 2:
            out["PitLaneX"] = [p[0] for p in pit]
            out["PitLaneY"] = [p[1] for p in pit]
        else:
            notes.append(f"pitLane shape not recognised: {_shape(features['pitLane'])}")
            failed.add("pitLane")

    if "sectors" in features:
        raw = features["sectors"]
        items = _items(raw.get("markers", raw) if isinstance(raw, dict) else raw)
        # v2 (2026): each sector is {startPoint: marker, segments: [...]}; its
        # boundary is the start point (the site drops the one on the line).
        items = [i["startPoint"] if isinstance(i, dict) and isinstance(i.get("startPoint"), dict) else i for i in items]
        if items and all(isinstance(i, dict) and "number" in i for i in items):
            items = sorted(items, key=lambda i: _num(i.get("number")) or 0)
        points = [_xy(i, track) for i in items]
        if points and all(p is not None for p in points):
            out["SectorX"] = [p[0] for p in points]  # type: ignore[index]
            out["SectorY"] = [p[1] for p in points]  # type: ignore[index]
        else:
            notes.append(f"sectors shape not recognised: {_shape(raw)}")
            failed.add("sectors")

    if "drs" in features:
        raw = features["drs"]
        zones_raw = raw.get("zones", raw.get("activationZones")) if isinstance(raw, dict) else raw
        detection_raw = (
            raw.get("detection", raw.get("detectionPoints", [])) if isinstance(raw, dict) else []
        )
        zones, numbers, detections = [], [], []
        for index, item in enumerate(_items(zones_raw)):
            zone = _zone(item, track)
            if zone is None:
                notes.append(f"drs zone shape not recognised: {_shape(item)}")
                failed.add("drs")
                continue
            zones.append(zone)
            numbers.append(_zone_number(item, index))
            inner = _xy(item.get("detection"), track) if isinstance(item, dict) else None
            if inner is not None:
                detections.append(inner)
        for item in _items(detection_raw):
            point = _xy(item, track)
            if point is not None:
                detections.append(point)
        if zones:
            out["DrsZoneNumber"] = numbers
            out["DrsZoneStartX"] = [z[0][0] for z in zones]
            out["DrsZoneStartY"] = [z[0][1] for z in zones]
            out["DrsZoneEndX"] = [z[1][0] for z in zones]
            out["DrsZoneEndY"] = [z[1][1] for z in zones]
        if detections:
            out["DrsDetectionX"] = [p[0] for p in detections]
            out["DrsDetectionY"] = [p[1] for p in detections]

    if "overtakeMode" in features:
        raw = features["overtakeMode"]
        if isinstance(raw, dict):
            for key, prefix in (("detection", "OvertakeDetection"), ("activation", "OvertakeActivation")):
                points = [_xy(i, track) for i in _items(raw.get(key))]
                points = [p for p in points if p is not None]
                if points:
                    out[f"{prefix}X"] = [p[0] for p in points]
                    out[f"{prefix}Y"] = [p[1] for p in points]
        else:
            notes.append(f"overtakeMode shape not recognised: {_shape(raw)}")
            failed.add("overtakeMode")

    if "straightModeZones" in features:
        zones, numbers = [], []
        low_zones, low_numbers = [], []
        for index, item in enumerate(_items(features["straightModeZones"])):
            # v2 (2026): {normalGrip: {activation, deactivation}} or {lowGrip: {...}}.
            # Normal-grip zones fill StraightMode*; low-grip zones go to
            # StraightModeLowGrip* (kept apart so the map never draws both).
            # A zone may carry one variant or both ({lowGrip, normalGrip}).
            if isinstance(item, dict) and item and set(item) <= {"normalGrip", "lowGrip"}:
                ok = True
                for grip in ("normalGrip", "lowGrip"):
                    if grip not in item:
                        continue
                    zone = _zone(item[grip], track)
                    if zone is None:
                        ok = False
                        continue
                    if grip == "lowGrip":
                        low_zones.append(zone)
                        low_numbers.append(len(low_zones))
                    else:
                        zones.append(zone)
                        numbers.append(len(zones))
                if not ok:
                    notes.append(f"straight-mode zone shape not recognised: {_shape(item)}")
                    failed.add("straightModeZones")
                continue
            zone = _zone(item, track)
            if zone is None:
                notes.append(f"straight-mode zone shape not recognised: {_shape(item)}")
                failed.add("straightModeZones")
                continue
            zones.append(zone)
            numbers.append(_zone_number(item, index))
        if zones:
            out["StraightModeZoneNumber"] = numbers
            out["StraightModeStartX"] = [z[0][0] for z in zones]
            out["StraightModeStartY"] = [z[0][1] for z in zones]
            out["StraightModeEndX"] = [z[1][0] for z in zones]
            out["StraightModeEndY"] = [z[1][1] for z in zones]
        if low_zones:
            out["StraightModeLowGripZoneNumber"] = low_numbers
            out["StraightModeLowGripStartX"] = [z[0][0] for z in low_zones]
            out["StraightModeLowGripStartY"] = [z[0][1] for z in low_zones]
            out["StraightModeLowGripEndX"] = [z[1][0] for z in low_zones]
            out["StraightModeLowGripEndY"] = [z[1][1] for z in low_zones]
    return out, notes, failed


def _shape(value, depth: int = 0) -> str:
    """A short description of a JSON value's shape, for the log."""
    if isinstance(value, dict):
        if depth > 1:
            return "{…}"
        return "{" + ", ".join(f"{k}: {_shape(v, depth + 1)}" for k, v in list(value.items())[:8]) + "}"
    if isinstance(value, list):
        return f"[{len(value)} × {_shape(value[0], depth + 1) if value else '…'}]"
    return type(value).__name__


# v2 field groups and the snap limit each is checked against.
_V2_GROUPS = (
    (("PitLaneX", "PitLaneY"), (), V2_PIT_SNAP),
    (("SectorX", "SectorY"), (), V2_SNAP),
    (("DrsZoneStartX", "DrsZoneStartY"), ("DrsZoneEndX", "DrsZoneEndY", "DrsZoneNumber"), V2_SNAP),
    (("DrsZoneEndX", "DrsZoneEndY"), ("DrsZoneStartX", "DrsZoneStartY", "DrsZoneNumber"), V2_SNAP),
    (("DrsDetectionX", "DrsDetectionY"), (), V2_SNAP),
    (("OvertakeDetectionX", "OvertakeDetectionY"), (), V2_SNAP),
    (("OvertakeActivationX", "OvertakeActivationY"), (), V2_SNAP),
    (("StraightModeStartX", "StraightModeStartY"), ("StraightModeEndX", "StraightModeEndY", "StraightModeZoneNumber"), V2_SNAP),
    (("StraightModeEndX", "StraightModeEndY"), ("StraightModeStartX", "StraightModeStartY", "StraightModeZoneNumber"), V2_SNAP),
    (("StraightModeLowGripStartX", "StraightModeLowGripStartY"), ("StraightModeLowGripEndX", "StraightModeLowGripEndY", "StraightModeLowGripZoneNumber"), V2_SNAP),
    (("StraightModeLowGripEndX", "StraightModeLowGripEndY"), ("StraightModeLowGripStartX", "StraightModeLowGripStartY", "StraightModeLowGripZoneNumber"), V2_SNAP),
)


def checked_v2_fields(fields: Dict[str, list], track_x, track_y) -> Tuple[Dict[str, list], List[str]]:
    """``fields`` minus any group whose points sit away from the file's outline (another frame or layout)."""
    xs = [v for v in (track_x or []) if _num(v) is not None]
    ys = [v for v in (track_y or []) if _num(v) is not None]
    if len(xs) < 20 or len(xs) != len(ys):
        return {}, ["the file has no outline (TrackX/TrackY): v2 fields skipped"]
    outline = np.column_stack([np.array(xs, dtype=float), np.array(ys, dtype=float)])
    out = dict(fields)
    notes: List[str] = []
    for (kx, ky), companions, limit in _V2_GROUPS:
        if kx not in out:
            continue
        pts = np.column_stack([np.array(out[kx], dtype=float), np.array(out[ky], dtype=float)])
        far = [
            float(np.sqrt(((outline - p) ** 2).sum(axis=1)).min()) for p in pts
        ]
        if max(far) > limit:
            notes.append(f"{kx[:-1]}: a point {max(far) / 10:.0f} m from the outline, group dropped")
            for key in (kx, ky, *companions):
                out.pop(key, None)
    return out, notes


def with_v2(base: Dict, fields: Dict[str, list]) -> Dict:
    """``base`` with every v2 field replaced by ``fields`` (appended after the other fields)."""
    out = {k: v for k, v in base.items() if k not in V2_KEYS}
    out.update({k: fields[k] for k in V2_KEYS if k in fields})
    return out


def v2_of(data: Optional[Dict]) -> Dict[str, list]:
    return {k: data[k] for k in V2_KEYS if data and k in data}


# -- corners.json -------------------------------------------------------------------


_SECTION_KEYS = (
    "Section", "SectionType", "SectionStartPercent", "SectionEndPercent",
    "SectionStartDistance", "SectionEndDistance",
)
# Fields of the current layout that an older-layout file lacks.
_CURRENT_LAYOUT_KEYS = ("CornerLetter", "MarshalLightNumber", "CircuitKey")


def corners_payload(mv: Dict, samples, total, section_rows) -> Dict:
    """corners.json as R.py builds it from FastF1's CircuitInfo."""
    corners = mv.get("corners") or []
    if samples is not None:
        distances = marker_distances(corners, samples)
        details_info = SimpleNamespace(
            marshal_lights={"Distance": marker_distances(mv.get("marshalLights") or [], samples)},
            marshal_sectors={"Distance": marker_distances(mv.get("marshalSectors") or [], samples)},
        )
    else:
        # No reference lap anywhere: MultiViewer's own distances (meters).
        total = None
        distances = [float(c.get("length", 0.0)) / 10 for c in corners]
        details_info = None
    result = {
        "CornerNumber": [int(c.get("number", 0)) for c in corners],
        "X": [float((c.get("trackPosition") or {}).get("x", 0.0)) for c in corners],
        "Y": [float((c.get("trackPosition") or {}).get("y", 0.0)) for c in corners],
        "Angle": [float(c.get("angle", 0.0)) for c in corners],
        "Distance": distances,
        "Rotation": float(mv.get("rotation", 0.0)),
    }
    add_sections(result, section_rows, total)
    result.update(build_circuit_details(mv, details_info))
    return result


def with_sections(old: Dict, section_rows, total) -> Dict:
    """``old`` with its section fields recomputed, placed after Rotation as R.py writes them."""
    sections = {"Distance": old.get("Distance")}
    add_sections(sections, section_rows, total)
    del sections["Distance"]
    out: Dict = {}
    for key, value in old.items():
        if key in _SECTION_KEYS:
            continue
        out[key] = value
        if key == "Rotation":
            out.update(sections)
    if "Section" not in out:
        out.update(sections)
    return out


def _same_sections(old: Dict, new: Dict) -> bool:
    """The same section content: types, bounds and per-corner sections, distances known alike.

    The section distances follow the reference lap, which an earlier run may
    have taken from another session; that alone does not rewrite a file.
    """
    if any(old.get(k) != new[k] for k in _SECTION_KEYS[:4]):
        return False
    for key in _SECTION_KEYS[4:]:
        a, b = old.get(key), new[key]
        if a is None or len(a) != len(b) or any((x is None) != (y is None) for x, y in zip(a, b)):
            return False
    return True


def backfill(
    year: int,
    repo_path: str,
    events: Optional[List[str]] = None,
    full: bool = False,
    v2: bool = False,
    dry_run: bool = False,
) -> None:
    start = time.time()
    repo = Repo(repo_path)
    sessions: Dict[Tuple[str, str], set] = {}
    drivers_laps: Dict[Tuple[str, str], List[str]] = {}
    for name in repo.oids:
        m = _SESSION_FILE_RE.match(name)
        if m and not m.group(1).startswith("."):
            sessions.setdefault((m.group(1), m.group(2)), set()).add(m.group(3))
            continue
        m = _DRIVER_FILE_RE.match(name)
        if m and m.group(4) == "laptimes.json":
            drivers_laps.setdefault((m.group(1), m.group(2)), []).append(name)
    targets = sorted(
        k for k, files in sessions.items()
        if (not events or k[0] in events) and ("session_info.json" in files or "corners.json" in files)
    )

    # Batch 1: circuit identity, laps, existing corners.
    first = []
    for e, s in targets:
        first += [f"{e}/{s}/session_info.json", f"{e}/{s}/corners.json"]
        if "session_laptimes.json" in sessions[(e, s)]:
            first.append(f"{e}/{s}/session_laptimes.json")
        else:
            first += drivers_laps.get((e, s), [])
    blobs = repo.read_many(first)

    def laps_of(e, s):
        path = f"{e}/{s}/session_laptimes.json"
        if path in blobs:
            return orjson.loads(blobs[path])
        merged: Dict[str, list] = {"drv": [], "lap": [], "time": [], "pb": []}
        for p in sorted(drivers_laps.get((e, s), [])):
            laps = orjson.loads(blobs[p])
            for k in merged:
                merged[k] += list(laps.get(k) or [])
        return merged

    fastest = {k: fastest_lap(laps_of(*k)) for k in targets}
    tel_paths = {
        k: f"{k[0]}/{k[1]}/{f[0]}/{f[1]}_tel.json" for k, f in fastest.items() if f is not None
    }
    tels = repo.read_many(list(tel_paths.values()))  # batch 2
    reference = {
        k: reference_samples(orjson.loads(tels[p])) if p in tels else (None, None)
        for k, p in tel_paths.items()
    }

    def borrow(e, index):
        for other in REFERENCE_SESSION_ORDER:
            value = reference.get((e, other), (None, None))
            if value[index] is not None:
                return value, other
        return (None, None), None

    written, sections_only, unchanged, failed, notes = [], 0, 0, [], []
    v2_only = 0
    for e, s in targets:
        label = f"{e}/{s}"
        info_raw = blobs.get(f"{label}/session_info.json")
        old_raw = blobs.get(f"{label}/corners.json")
        old = orjson.loads(old_raw) if old_raw is not None else None
        if old is None and fastest.get((e, s)) is None:
            continue  # a session without laps (cancelled) gets no corners.json
        if info_raw is not None:
            circuit = orjson.loads(info_raw)["session_info"]["Meeting"]["Circuit"]
            circuit_key, short_name = circuit.get("Key"), circuit.get("ShortName") or ""
        else:
            circuit_key, short_name = old.get("CircuitKey"), old.get("CircuitName") or ""
        if circuit_key is None:
            failed.append(f"{label}: no circuit key")
            continue
        section_rows = load_sections(sections_file(int(circuit_key), short_name, year))
        samples, total = reference.get((e, s), (None, None))

        def v2_fields_for(data: Dict) -> Optional[Dict[str, list]]:
            """This file's v2 fields from the API (None = leave the file's own as they are)."""
            v2_key = V2_KEY_BY_SHORT_NAME.get(short_name, int(circuit_key))
            payload_v2 = mv_circuit_v2(v2_key, year)
            if payload_v2 is None:
                notes.append(f"{label}: no v2 circuit data for key {v2_key}; v2 fields kept as they are")
                return None
            fields, shape_notes, failed_groups = v2_features(payload_v2)
            for line in shape_notes:
                notes.append(f"{label}: v2 {line}")
            if fields is None:
                notes.append(f"{label}: v2 fields kept as they are")
                return None
            fields, frame_notes = checked_v2_fields(fields, data.get("TrackX"), data.get("TrackY"))
            for line in frame_notes:
                notes.append(f"{label}: v2 {line}")
            # a feature whose shape was not understood keeps the file's own fields
            kept = v2_of(old)
            for group in failed_groups:
                for key in V2_GROUP_KEYS[group]:
                    fields.pop(key, None)
                    if key in kept:
                        fields[key] = kept[key]
            if dry_run:
                counts = {k: len(v) for k, v in fields.items() if k.endswith("X") or k.endswith("Number")}
                notes.append(f"{label}: v2 would write {counts or 'nothing'}")
            return fields

        if old is not None and not full and all(k in old for k in _CURRENT_LAYOUT_KEYS):
            if total is None:
                (_, total), other = borrow(e, 1)
                if other:
                    notes.append(f"{label}: section distances from the {other} lap")
            new = with_sections(old, section_rows, total)
            same_sections = _same_sections(old, new)
            # sections that only moved with the reference lap keep the old values
            new = old if same_sections else new
            if v2:
                fields = v2_fields_for(new)
                if fields is not None:
                    new = with_v2(new, fields)
            if same_sections and v2_of(new) == v2_of(old):
                unchanged += 1
                continue
            payload = orjson.dumps(new)
            if same_sections:
                v2_only += 1
            else:
                sections_only += 1
        else:
            mv = mv_circuit(int(circuit_key), year)
            if not mv or not mv.get("corners"):
                failed.append(f"{label}: no MultiViewer circuit data for key {circuit_key}")
                continue
            if samples is None:
                (samples, total), other = borrow(e, 0)
                notes.append(
                    f"{label}: reference lap from {other}" if other
                    else f"{label}: MultiViewer distances only"
                )
            built = corners_payload(mv, samples, total, section_rows)
            fields = v2_fields_for(built) if v2 else None
            # without a fresh v2 answer the file keeps the v2 fields it had (--full included)
            built = with_v2(built, fields if fields is not None else v2_of(old))
            payload = orjson.dumps(built)
            if payload == old_raw:
                unchanged += 1
                continue
        if dry_run:
            written.append(f"{label}/corners.json")
            continue
        out = os.path.join(repo_path, label, "corners.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(payload)
        written.append(f"{label}/corners.json")

    if dry_run:
        logger.info("dry run: nothing written or staged; files that would change:")
        for name in written:
            logger.info(f"  would write: {name}")
    for i in range(0, len(written) if not dry_run else 0, 200):
        repo._git("add", "--sparse", "--", *written[i : i + 200])
    logger.info(
        f"{year} done in {time.time() - start:.1f}s: {len(written)} written and staged "
        f"({sections_only} section fields only, {v2_only} v2 fields only, "
        f"{len(written) - sections_only - v2_only} built in full), "
        f"{unchanged} unchanged, {len(failed)} failed"
    )
    for line in failed:
        logger.info(f"  failed: {line}")
    for line in notes:
        logger.info(f"  note: {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild corners.json in a season repo.")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--repo", default=".", help="checkout or partial clone of the season")
    parser.add_argument("--full", action="store_true", help="rebuild current-layout files too")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="also add MultiViewer v2 map-layer fields (pit lane, sectors, zones); "
        "needs MultiViewer's written permission",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="log what would change; write and stage nothing"
    )
    parser.add_argument("events", nargs="*", help="only these event folders")
    args = parser.parse_args()
    backfill(args.year, args.repo, args.events, args.full, args.v2, args.dry_run)


if __name__ == "__main__":
    main()
