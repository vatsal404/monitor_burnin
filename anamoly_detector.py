#!/usr/bin/env python3
"""
Burn-in box dashboard monitor.

Runs forever in a loop and checks, every CHECK_INTERVAL_SECONDS:

  1. Is the dashboard reachable at all?
     -> if fetching either txt file fails continuously for
        UNREACHABLE_THRESHOLD_SECONDS, alarm.

  2. Are the plots actually updating?
     -> reads the "Datetime" panel's txt file ("Updated plots ... at <time>")
        and alarms if that timestamp differs from the local system clock by
        more than DATETIME_DRIFT_THRESHOLD_SECONDS.

  3. Is new DewPoint data actually arriving?
     -> compares DewPoint.txt's newest row timestamp against the
        Datetime.txt timestamp and alarms if they disagree by more than
        TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS.

  4. Is data being taken consistently (no gaps)?
     -> looks at the spacing between consecutive DewPoint timestamps and
        alarms if the most recent gap is much bigger than the normal ~7-8s.

  5. Did the dew point ever turn around before getting cold enough?
     -> walks the DewPoint series, finds the most recent local minimum
        (trough) and alarms if that trough is above DEWPOINT_THRESHOLD_C.

  6. Temperature vs dew-point checks:

     ChillerSetTemperature (file stem contains "ChillerSet"):
       -> ALARM if chiller set temp <= dew point (it must stay ABOVE dew point).
          No margin windows; just the hard crossing test.

     All other *Temperature files:
       -> margin = temperature - dewpoint
          * margin < TEMP_DEWPOINT_DANGER_C  -> ALARM   (condensation risk)
          * margin < TEMP_DEWPOINT_WARNING_C -> WARNING  (getting close)

  7. SummaryNoise JSON analysis:
     -> reads all SummaryNoise_*.json files.  Each file has the structure:
          { "<device_id>": { "<iteration_id>": { "mean": X, "median": Y, ... } } }
        For every iteration, raises a warning if abs(mean - median) exceeds
        SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD.

  All anomalies are appended to anomalies.json with fields:
    column, anomaly_type (temp/permanent), anomaly_level (warning/critical),
    anomaly_reason, timestamp, source.

Output modes
------------
  Default (silent):  Only writes to anomalies.json. No terminal output,
                     no beep sounds.

  --live flag:       Prints coloured ALARM/WARNING lines to the terminal
                     AND plays beep sounds. Useful when you want to watch
                     the monitor interactively.

Usage:
  python anamoly_detector.py                        # silent / JSON-only
  python anamoly_detector.py --live                 # verbose + beeps
  python anamoly_detector.py test <run_number>      # replay, silent
  python anamoly_detector.py test <run_number> --live  # replay, verbose
"""

import re
import sys
import time
import json
import glob
import platform
import logging
import subprocess
from bisect import bisect_right
from datetime import datetime
from pathlib import Path


import requests
import numpy as np

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BASE_URL        = "http://10.4.11.79"
RUNS_BASE_DIR   = Path("/home/vsinha/remote_server")
CURRENT_RUN_DIR = RUNS_BASE_DIR / "Current_Run"

DATETIME_TXT_URL         = f"{BASE_URL}/Current_Run/Datetime.txt"
DEWPOINT_TXT_URL         = f"{BASE_URL}/Current_Run/DewPoint.txt"
TEMPERATURE_URL_TEMPLATE = BASE_URL + "/Current_Run/{name}.txt"

# JSON output file for anomalies
ANOMALY_JSON_PATH = Path("anomalies.json")

CHECK_INTERVAL_SECONDS                  = 60
UNREACHABLE_THRESHOLD_SECONDS           = 5 * 60
DATETIME_DRIFT_THRESHOLD_SECONDS        = 4 * 60
TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS = 4 * 60
GAP_MULTIPLIER                          = 5
DEWPOINT_THRESHOLD_C                    = -35   # alarm if trough is warmer than this

# SummaryNoise mean vs median divergence threshold.
# A warning is raised for any iteration where abs(mean - median) > this value.
SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD = 0.01   # <-- adjust as needed

# Trough gating
STARTUP_IGNORE_MINUTES   = 0
DEWPOINT_MINIMUM_DEPTH_C = 0

# Slope estimation
SLOPE_WINDOW_MINUTES = 15
SLOPE_SMOOTH_SECONDS = 120

# Temperature vs dew-point margins  (NOT applied to ChillerSetTemperature)
TEMP_DEWPOINT_DANGER_C  = 5   # ALARM   if margin below this
TEMP_DEWPOINT_WARNING_C = 8   # WARNING if margin below this

REQUEST_TIMEOUT  = 10
ALARM_BEEP_COUNT = 10

# ---------------------------------------------------------------------------
# Runtime flag: set to True by --live on the command line
# ---------------------------------------------------------------------------
VERBOSE = False   # will be overwritten by parse_args()


# ---------------------------------------------------------------------------
# Colour codes
# ---------------------------------------------------------------------------
RED, GREEN, YELLOW, RESET = "\033[91m", "\033[92m", "\033[93m", "\033[0m"

# ---------------------------------------------------------------------------
# Logging (only matters in --live mode; in silent mode we suppress it)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("burnin_monitor")


def _log_enabled():
    """Return True only when running in verbose (--live) mode."""
    return VERBOSE


# ---------------------------------------------------------------------------
# JSON anomaly writer
# ---------------------------------------------------------------------------
def _load_anomaly_log() -> list:
    if ANOMALY_JSON_PATH.exists():
        try:
            with open(ANOMALY_JSON_PATH, "r") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def append_anomaly(
    column: str,
    anomaly_type: str,    # "temp" | "permanent"
    anomaly_level: str,   # "warning" | "critical"
    anomaly_reason: str,
    source: str = "",
):
    """
    Append one anomaly record to ANOMALY_JSON_PATH.

    Schema
    ------
    {
      "column"        : str,   # sensor / data column the anomaly relates to
      "anomaly_type"  : str,   # "temp" (transient) or "permanent"
      "anomaly_level" : str,   # "warning" or "critical"
      "anomaly_reason": str,   # human-readable description
      "timestamp"     : str,   # wall-clock time the anomaly was detected
      "source"        : str    # file path or URL the data came from
    }
    """
    record = {
        "column":         column,
        "anomaly_type":   anomaly_type,
        "anomaly_level":  anomaly_level,
        "anomaly_reason": anomaly_reason,
        "timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source":         source,
    }
    log_data = _load_anomaly_log()
    log_data.append(record)
    with open(ANOMALY_JSON_PATH, "w") as f:
        json.dump(log_data, f, indent=2)


# ---------------------------------------------------------------------------
# Beep  (only called in --live mode)
# ---------------------------------------------------------------------------
def beep(times: int = ALARM_BEEP_COUNT):
    if not VERBOSE:
        return
    system = platform.system()
    try:
        if system == "Darwin":
            for _ in range(times):
                subprocess.run(["afplay", "/System/Library/Sounds/Sosumi.aiff"],
                               check=False, timeout=5,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Windows":
            import winsound
            for _ in range(times):
                winsound.Beep(1000, 400)
        elif system == "Linux":
            sound_file = "/usr/share/sounds/freedesktop/stereo/bell.oga"
            played = False
            for cmd in (["paplay", sound_file], ["aplay", "-q", sound_file]):
                try:
                    for _ in range(times):
                        subprocess.run(cmd, check=True, timeout=5,
                                       stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
                    played = True
                    break
                except Exception:
                    continue
            if not played:
                for _ in range(times):
                    print("\a", end="", flush=True)
                    time.sleep(0.3)
        else:
            for _ in range(times):
                print("\a", end="", flush=True)
                time.sleep(0.3)
    except Exception:
        try:
            for _ in range(times):
                print("\a", end="", flush=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# alert / warn / ok / info
# All terminal output is suppressed unless VERBOSE is True.
# JSON writing always happens regardless of VERBOSE.
# ---------------------------------------------------------------------------
def alert(message: str, column: str = "", source: str = ""):
    append_anomaly(
        column=column or "unknown",
        anomaly_type="temp",
        anomaly_level="critical",
        anomaly_reason=message,
        source=source,
    )
    if VERBOSE:
        log.warning(f"{RED}*** ALARM: {message} ***{RESET}")
        beep()


def warn(message: str, column: str = "", source: str = ""):
    append_anomaly(
        column=column or "unknown",
        anomaly_type="temp",
        anomaly_level="warning",
        anomaly_reason=message,
        source=source,
    )
    if VERBOSE:
        log.warning(f"{YELLOW}*** WARNING: {message} ***{RESET}")


def ok(message: str):
    if VERBOSE:
        log.info(f"{GREEN}{message}{RESET}")


def info(message: str):
    if VERBOSE:
        log.info(message)


# ---------------------------------------------------------------------------
# fetch / parse
# ---------------------------------------------------------------------------
def fetch_text(url: str) -> str:
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.text


def read_local_text(path: Path) -> str:
    return path.read_text(errors="replace")


def parse_datetime_txt(text: str) -> datetime:
    m = re.search(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text)
    if not m:
        raise ValueError(f"Could not find a timestamp in Datetime.txt: {text!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")


ROW_RE = re.compile(
    r"(\d+)\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+(-?\d+(?:\.\d+)?)"
)


def parse_timeseries_txt(text: str):
    """Returns [(unixtime, datetime, value), ...] sorted oldest->newest."""
    rows = []
    for m in ROW_RE.finditer(text):
        rows.append((
            int(m.group(1)),
            datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S"),
            float(m.group(3)),
        ))
    rows.sort(key=lambda r: r[0])
    return rows


def build_lookup_arrays(rows):
    if not rows:
        return None, None, rows
    unix_arr = np.array([r[0] for r in rows], dtype=np.int64)
    val_arr  = np.array([r[2] for r in rows], dtype=np.float64)
    return unix_arr, val_arr, rows


def lookup_at_or_before(unix_arr, rows, query_unix: int):
    if unix_arr is None or len(unix_arr) == 0:
        return None
    idx = bisect_right(unix_arr, query_unix) - 1
    if idx < 0:
        return None
    return rows[idx]


# ---------------------------------------------------------------------------
# Temperature file discovery via glob
# ---------------------------------------------------------------------------
def _is_chiller_set(name: str) -> bool:
    """True when the sensor stem refers to the chiller set-point temperature."""
    return "chillerset" in name.lower() or "chiller_set" in name.lower()


def discover_temperature_names(run_dir: Path) -> list[str]:
    """
    Return stem names (without .txt) for every *Temperature.txt file
    found under run_dir, discovered via glob.
    Falls back to a hard-coded list if run_dir has none.
    """
    found = [p.stem for p in sorted(run_dir.glob("*Temperature.txt"))]
    if found:
        return found
    return [
        "AmbientTemperature",
        "FrameTemperature",
        "ModuleCarrier1LeftTemperature",
        "ModuleCarrier1RightTemperature",
        "ModuleCarrier2LeftTemperature",
        "ModuleCarrier2RightTemperature",
        "ModuleCarrier3LeftTemperature",
        "ModuleCarrier3RightTemperature",
        "ModuleCarrier4LeftTemperature",
        "ModuleCarrier4RightTemperature",
        "ModuleCarrier5LeftTemperature",
        "ModuleCarrier5RightTemperature",
    ]


def discover_temperature_names_live() -> list[str]:
    return discover_temperature_names(CURRENT_RUN_DIR)


# ---------------------------------------------------------------------------
# SummaryNoise JSON analysis
# ---------------------------------------------------------------------------
def check_summary_noise_files(run_dir: Path, source_tag: str = "") -> list:
    """
    Find all SummaryNoise_*.json files in run_dir.

    Expected JSON structure
    -----------------------
    {
      "<device_id>": {
        "<iteration_id>": {
          "mean":   <float>,
          "median": <float>,
          "Temp":   <float>,
          "Datetime": "...",
          ...                   # other fields are ignored
        },
        ...
      },
      ...
    }

    For every iteration entry that contains both "mean" and "median", raises a
    warning when abs(mean - median) > SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD.

    Returns a list of event dicts (one per triggered iteration).
    """
    pattern = str(run_dir / "SummaryNoise_*.json")
    matched = sorted(glob.glob(pattern))

    if not matched:
        info(f"No SummaryNoise_*.json files found in {run_dir}")
        return []

    events = []
    for filepath in matched:
        fname = Path(filepath).name
        src   = source_tag or filepath
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            warn(f"Could not read {fname}: {e}", column="SummaryNoise", source=src)
            continue

        if not isinstance(data, dict):
            warn(f"{fname}: expected a JSON object at top level, got {type(data).__name__}",
                 column="SummaryNoise", source=src)
            continue

        # Walk  device_id -> iteration_id -> iteration_dict
        for device_id, iterations in data.items():
            if not isinstance(iterations, dict):
                continue
            for iter_id, entry in iterations.items():
                if not isinstance(entry, dict):
                    continue

                mean_val   = entry.get("mean")
                median_val = entry.get("median")

                # Skip iterations that don't carry both fields
                if mean_val is None or median_val is None:
                    continue
                if not isinstance(mean_val, (int, float)) or \
                   not isinstance(median_val, (int, float)):
                    continue

                mean_val   = float(mean_val)
                median_val = float(median_val)
                diff       = abs(mean_val - median_val)

                # Human-friendly label: device / iteration / temperature
                temp_label = (f"  Temp={entry['Temp']} °C"
                              if isinstance(entry.get("Temp"), (int, float)) else "")
                dt_label   = (f"  @ {entry['Datetime']}"
                              if isinstance(entry.get("Datetime"), str) else "")
                col_label  = f"{device_id} / iter {iter_id}{temp_label}{dt_label}"

                if diff > SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD:
                    reason = (
                        f"SummaryNoise '{fname}' [{col_label}]: "
                        f"mean={mean_val:.4g}, median={median_val:.4g}, "
                        f"diff={diff:.4g} > threshold {SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD}"
                    )
                    warn(reason, column=device_id, source=src)
                    events.append({
                        "check":     "summary_noise_mean_median",
                        "file":      fname,
                        "device_id": device_id,
                        "iter_id":   iter_id,
                        "mean":      mean_val,
                        "median":    median_val,
                        "diff":      diff,
                        "level":     "warning",
                        "msg":       reason,
                    })
                else:
                    info(f"  {fname} [{col_label}]: "
                         f"mean={mean_val:.4g}, median={median_val:.4g}, "
                         f"diff={diff:.4g} — OK")

    return events


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------
def fresh_state():
    return {
        "unreachable_since":        None,
        "unreachable_alarm_raised": False,
        "datetime_drift_alarm":     False,
        "timestamp_mismatch_alarm": False,
        "gap_alarm":                False,
        "last_min_alarm_unixtime":  None,
        "current_cycle_min":        float("inf"),
        "current_cycle_min_time":   None,
        "previous_slope":           None,
        "run_start_unix":           None,
        "reached_min_depth":        False,
        # per-sensor alarm state  {name: {"alarm": bool, "warn": bool}}
        "temp_states":              {},
    }


state = fresh_state()


# ---------------------------------------------------------------------------
# live-mode check helpers
# ---------------------------------------------------------------------------
def handle_unreachable(err: Exception):
    now = datetime.now()
    if state["unreachable_since"] is None:
        state["unreachable_since"] = now
        info(f"Dashboard unreachable ({err}). Starting "
             f"{UNREACHABLE_THRESHOLD_SECONDS}s grace period.")
        return
    downtime = (now - state["unreachable_since"]).total_seconds()
    if downtime >= UNREACHABLE_THRESHOLD_SECONDS:
        if not state["unreachable_alarm_raised"]:
            alert(f"Dashboard has been unreachable for {downtime:.0f}s: {err}",
                  column="Dashboard", source=BASE_URL)
        state["unreachable_alarm_raised"] = True
    else:
        info(f"Dashboard still unreachable ({downtime:.0f}s so far): {err}")


def handle_reachable():
    if state["unreachable_since"] is not None:
        downtime = (datetime.now() - state["unreachable_since"]).total_seconds()
        if state["unreachable_alarm_raised"]:
            ok(f"Dashboard reachable again after {downtime:.0f}s of downtime.")
        state["unreachable_since"] = None
        state["unreachable_alarm_raised"] = False


def check_datetime_drift(last_update: datetime):
    drift = abs((datetime.now() - last_update).total_seconds())
    if drift > DATETIME_DRIFT_THRESHOLD_SECONDS:
        if not state["datetime_drift_alarm"]:
            alert(f"Datetime.txt time ({last_update}) differs from system clock "
                  f"by {drift:.0f}s (> {DATETIME_DRIFT_THRESHOLD_SECONDS}s).",
                  column="Datetime", source=DATETIME_TXT_URL)
        state["datetime_drift_alarm"] = True
    else:
        if state["datetime_drift_alarm"]:
            ok(f"Datetime.txt back in sync ({drift:.0f}s).")
        state["datetime_drift_alarm"] = False
        info(f"Datetime.txt time {last_update} is {drift:.0f}s from system clock - OK")


def check_timestamp_consistency(last_update: datetime, newest_dewpoint_row):
    _, dew_dt, _ = newest_dewpoint_row
    diff = abs((last_update - dew_dt).total_seconds())
    if diff > TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS:
        if not state["timestamp_mismatch_alarm"]:
            alert(f"DewPoint.txt newest timestamp ({dew_dt}) and Datetime.txt "
                  f"({last_update}) disagree by {diff:.0f}s "
                  f"(> {TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS}s) - acquisition may have stalled.",
                  column="DewPoint", source=DEWPOINT_TXT_URL)
        state["timestamp_mismatch_alarm"] = True
    else:
        if state["timestamp_mismatch_alarm"]:
            ok("DewPoint.txt and Datetime.txt timestamps back in sync.")
        state["timestamp_mismatch_alarm"] = False
        info(f"DewPoint.txt and Datetime.txt timestamps agree - OK")


def check_sampling_gap(rows):
    if len(rows) < 2:
        return
    gap    = rows[-1][0] - rows[-2][0]
    deltas = sorted(rows[i + 1][0] - rows[i][0] for i in range(len(rows) - 1))
    median_gap = deltas[len(deltas) // 2] if deltas else gap
    if median_gap > 0 and gap > GAP_MULTIPLIER * median_gap:
        if not state["gap_alarm"]:
            alert(f"Irregular DewPoint sampling: last gap was {gap}s, expected ~{median_gap}s.",
                  column="DewPoint_Gap", source=DEWPOINT_TXT_URL)
        state["gap_alarm"] = True
    else:
        if state["gap_alarm"]:
            ok("DewPoint sampling gap closed back up.")
        state["gap_alarm"] = False


# ---------------------------------------------------------------------------
# Core trough logic
# ---------------------------------------------------------------------------
def _slope_for_window(rows_so_far: list, i: int, median_spacing_s: float) -> float | None:
    if median_spacing_s <= 0:
        return None
    window_pts = max(3, int(round(SLOPE_WINDOW_MINUTES * 60 / median_spacing_s)))
    start      = max(0, i - window_pts + 1)
    segment    = rows_so_far[start: i + 1]
    if len(segment) < 3:
        return None
    y = np.array([r[2] for r in segment], dtype=np.float64)
    if SLOPE_SMOOTH_SECONDS > 0:
        smooth_pts = max(1, int(round(SLOPE_SMOOTH_SECONDS / median_spacing_s)))
        if smooth_pts >= 2:
            kernel = np.ones(smooth_pts, dtype=np.float64) / smooth_pts
            y = np.convolve(y, kernel, mode="valid")
    if len(y) < 2:
        return None
    x     = np.arange(len(y), dtype=np.float64)
    slope = float(np.polyfit(x, y, 1)[0])
    return slope


def update_trough_state(s: dict, rows_so_far: list, i: int,
                        median_spacing_s: float = 8.0):
    unix_t, dt, dp_val = rows_so_far[i]
    if s["run_start_unix"] is None:
        s["run_start_unix"] = unix_t
    if dp_val < DEWPOINT_MINIMUM_DEPTH_C:
        s["reached_min_depth"] = True
    min_pts_needed = max(3, int(round(SLOPE_WINDOW_MINUTES * 60 / median_spacing_s)))
    if i < min_pts_needed - 1:
        return None
    slope = _slope_for_window(rows_so_far, i, median_spacing_s)
    if slope is None:
        return None
    prev_slope = s["previous_slope"]
    alarm_msg  = None
    if slope < 0:
        if dp_val < s["current_cycle_min"]:
            s["current_cycle_min"]      = dp_val
            s["current_cycle_min_time"] = dt
    elif prev_slope is not None and prev_slope < 0 and slope > 0:
        trough      = s["current_cycle_min"]
        trough_time = s["current_cycle_min_time"]
        if trough_time is not None:
            elapsed_s  = trough_time.timestamp() - s["run_start_unix"]
            in_startup = elapsed_s < STARTUP_IGNORE_MINUTES * 60
            if in_startup:
                info(f"  Trough {trough:.2f} °C at {trough_time} ignored "
                     f"(within {STARTUP_IGNORE_MINUTES}-min startup window)")
            elif not s["reached_min_depth"]:
                info(f"  Trough {trough:.2f} °C at {trough_time} ignored "
                     f"(system hasn't yet reached {DEWPOINT_MINIMUM_DEPTH_C} °C "
                     f"- still ramping down)")
            elif trough > DEWPOINT_THRESHOLD_C:
                if s["last_min_alarm_unixtime"] != trough_time.timestamp():
                    alarm_msg = (f"DewPoint trough only reached {trough:.2f} °C "
                                 f"(threshold = {DEWPOINT_THRESHOLD_C:.2f} °C) "
                                 f"[slope window {SLOPE_WINDOW_MINUTES} min, "
                                 f"smoother {SLOPE_SMOOTH_SECONDS} s]")
                    s["last_min_alarm_unixtime"] = trough_time.timestamp()
        s["current_cycle_min"]      = float("inf")
        s["current_cycle_min_time"] = None
    s["previous_slope"] = slope
    return alarm_msg


def _estimate_spacing(rows: list) -> float:
    if len(rows) < 2:
        return 8.0
    gaps = [rows[j + 1][0] - rows[j][0] for j in range(min(len(rows) - 1, 500))]
    return float(np.median(gaps)) if gaps else 8.0


def check_dewpoint_minimum(rows):
    min_pts = max(3, int(round(SLOPE_WINDOW_MINUTES * 60 / _estimate_spacing(rows))))
    if len(rows) < min_pts:
        info(f"Not enough DewPoint points for {SLOPE_WINDOW_MINUTES}-min slope window "
             f"(have {len(rows)}, need ~{min_pts}).")
        return
    spacing = _estimate_spacing(rows)
    msg = update_trough_state(state, rows, len(rows) - 1, median_spacing_s=spacing)
    if msg:
        alert(msg, column="DewPoint_Trough", source=DEWPOINT_TXT_URL)
    info(f"Current DewPoint={rows[-1][2]:.2f} °C | "
         f"slope window={SLOPE_WINDOW_MINUTES} min (~{min_pts} pts at {spacing:.1f}s spacing) | "
         f"reached_min_depth={state['reached_min_depth']}")


# ---------------------------------------------------------------------------
# Temperature vs dew-point checks
# ---------------------------------------------------------------------------
def _check_chiller_set_temp(name: str, temp_C: float, dewpoint_C: float,
                             dt, ts_state: dict, source: str,
                             silent: bool) -> dict | None:
    """
    Chiller set-point rule:
      The chiller set temperature must stay strictly ABOVE the dew point.
      If chiller_set_temp <= dewpoint -> ALARM (crossing or at dew point).
      No warning band; just the hard boundary.
    Returns an event dict or None.
    """
    if temp_C <= dewpoint_C:
        ev = {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
              "margin": temp_C - dewpoint_C, "level": "alarm", "dt": dt}
        if not ts_state["alarm"]:
            msg = (f"{name}: chiller set temperature {temp_C:.2f} °C has crossed "
                   f"the dew point ({dewpoint_C:.2f} °C). "
                   f"Condensation risk — chiller set point must remain above dew point!")
            if not silent:
                alert(msg, column=name, source=source)
            else:
                append_anomaly(column=name, anomaly_type="temp",
                               anomaly_level="critical", anomaly_reason=msg,
                               source=source)
                if VERBOSE:
                    print(f"{RED}ALARM   {name}: {msg}{RESET}")
        ts_state["alarm"] = True
        ts_state["warn"]  = True
        return ev
    else:
        if ts_state["alarm"]:
            ok(f"{name}: chiller set temp {temp_C:.2f} °C is back above "
               f"dew point {dewpoint_C:.2f} °C - OK")
        ts_state["alarm"] = False
        ts_state["warn"]  = False
        return None


def _check_regular_temp(name: str, temp_C: float, dewpoint_C: float,
                         dt, ts_state: dict, source: str,
                         silent: bool) -> dict | None:
    """
    Standard margin-based rule for all non-chiller-set sensors:
      margin = temp - dewpoint
      margin < TEMP_DEWPOINT_DANGER_C  -> ALARM
      margin < TEMP_DEWPOINT_WARNING_C -> WARNING
    Returns an event dict or None.
    """
    margin = temp_C - dewpoint_C

    if margin < TEMP_DEWPOINT_DANGER_C:
        ev = {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
              "margin": margin, "level": "alarm", "dt": dt}
        if not ts_state["alarm"]:
            msg = (f"{name}: {temp_C:.2f} °C is only {margin:.2f} °C above "
                   f"dew point {dewpoint_C:.2f} °C "
                   f"(danger threshold = {TEMP_DEWPOINT_DANGER_C} °C). "
                   f"Condensation risk!")
            if not silent:
                alert(msg, column=name, source=source)
            else:
                append_anomaly(column=name, anomaly_type="temp",
                               anomaly_level="critical", anomaly_reason=msg,
                               source=source)
                if VERBOSE:
                    print(f"{RED}ALARM   {name}: {msg}{RESET}")
        ts_state["alarm"] = True
        ts_state["warn"]  = True
        return ev

    elif margin < TEMP_DEWPOINT_WARNING_C:
        ev = {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
              "margin": margin, "level": "warning", "dt": dt}
        if not ts_state["warn"]:
            msg = (f"{name}: {temp_C:.2f} °C is only {margin:.2f} °C above "
                   f"dew point {dewpoint_C:.2f} °C "
                   f"(warning threshold = {TEMP_DEWPOINT_WARNING_C} °C). "
                   f"Getting close.")
            if not silent:
                warn(msg, column=name, source=source)
            else:
                append_anomaly(column=name, anomaly_type="temp",
                               anomaly_level="warning", anomaly_reason=msg,
                               source=source)
                if VERBOSE:
                    print(f"{YELLOW}WARNING {name}: {msg}{RESET}")
        ts_state["alarm"] = False
        ts_state["warn"]  = True
        return ev

    else:
        if not silent and (ts_state["alarm"] or ts_state["warn"]):
            ok(f"{name}: margin back to {margin:.2f} °C above dew point - OK")
        ts_state["alarm"] = False
        ts_state["warn"]  = False
        return None


def check_temperatures_vs_dewpoint(dewpoint_C: float, get_text_fn, s: dict,
                                   silent: bool = False,
                                   temp_names: list[str] | None = None):
    """
    Iterate over all temperature sensors and apply the appropriate check:
      - ChillerSet*  : must not cross (go at or below) the dew point.
      - All others   : margin-based warning / alarm.

    get_text_fn(name) -> raw text string or None.
    silent=True suppresses live log calls (used in replay inner loops).
    Returns list of event dicts.
    """
    events = []
    names  = temp_names or discover_temperature_names_live()

    for name in names:
        text = get_text_fn(name)
        if text is None:
            continue
        rows = parse_timeseries_txt(text)
        if not rows:
            continue

        _, dt, temp_C = rows[-1]
        ts_state      = s["temp_states"].setdefault(name, {"alarm": False, "warn": False})
        source        = TEMPERATURE_URL_TEMPLATE.format(name=name)

        if _is_chiller_set(name):
            ev = _check_chiller_set_temp(name, temp_C, dewpoint_C, dt,
                                         ts_state, source, silent)
        else:
            ev = _check_regular_temp(name, temp_C, dewpoint_C, dt,
                                     ts_state, source, silent)

        if ev is not None:
            events.append(ev)

    return events


# ---------------------------------------------------------------------------
# Live poll
# ---------------------------------------------------------------------------
def poll_once():
    try:
        datetime_text = fetch_text(DATETIME_TXT_URL)
        dewpoint_text = fetch_text(DEWPOINT_TXT_URL)
    except requests.exceptions.RequestException as e:
        handle_unreachable(e)
        return

    handle_reachable()

    last_update = parse_datetime_txt(datetime_text)
    check_datetime_drift(last_update)

    rows = parse_timeseries_txt(dewpoint_text)
    if not rows:
        alert("DewPoint.txt returned no parsable rows.",
              column="DewPoint", source=DEWPOINT_TXT_URL)
        return

    check_timestamp_consistency(last_update, rows[-1])
    check_sampling_gap(rows)
    check_dewpoint_minimum(rows)

    current_dewpoint = rows[-1][2]
    temp_names       = discover_temperature_names_live()

    def live_get_text(name):
        url = TEMPERATURE_URL_TEMPLATE.format(name=name)
        try:
            return fetch_text(url)
        except requests.exceptions.RequestException as e:
            info(f"  Could not fetch {name}.txt: {e}")
            return None

    check_temperatures_vs_dewpoint(current_dewpoint, live_get_text, state,
                                   temp_names=temp_names)

    check_summary_noise_files(CURRENT_RUN_DIR, source_tag=str(CURRENT_RUN_DIR))


# ---------------------------------------------------------------------------
# REPLAY mode  (fast — O(n log n) overall)
# ---------------------------------------------------------------------------
def replay_run(run_number: int):
    run_dir = RUNS_BASE_DIR / f"Run_{run_number}"
    if not run_dir.exists():
        print(f"{RED}Error: Run directory not found: {run_dir}{RESET}")
        sys.exit(1)

    if VERBOSE:
        print(f"\n{YELLOW}=== REPLAY MODE: {run_dir} ==={RESET}\n")

    # ---- Load DewPoint ----
    dp_path = run_dir / "DewPoint.txt"
    if not dp_path.exists():
        print(f"{RED}Error: DewPoint.txt not found in {run_dir}{RESET}")
        sys.exit(1)

    dew_rows = parse_timeseries_txt(read_local_text(dp_path))
    if not dew_rows:
        print(f"{RED}Error: DewPoint.txt has no parsable data.{RESET}")
        sys.exit(1)

    if VERBOSE:
        print(f"Loaded {len(dew_rows)} DewPoint rows  "
              f"({dew_rows[0][1]} -> {dew_rows[-1][1]})")

    dew_unix = np.array([r[0] for r in dew_rows], dtype=np.int64)

    # ---- Discover temperature files via glob ----
    temp_names = discover_temperature_names(run_dir)
    temp_lookup: dict[str, tuple] = {}
    found_names = []
    for name in temp_names:
        p = run_dir / f"{name}.txt"
        if p.exists():
            rows = parse_timeseries_txt(read_local_text(p))
            if rows:
                unix_arr, val_arr, rows = build_lookup_arrays(rows)
                temp_lookup[name] = (unix_arr, val_arr, rows)
                found_names.append(name)

    if VERBOSE:
        print(f"Temperature sensors found: "
              f"{', '.join(found_names) if found_names else 'none'}\n")

    if len(dew_unix) > 1:
        all_gaps   = np.diff(dew_unix)
        median_gap = float(np.median(all_gaps))
    else:
        median_gap = 0.0

    rs         = fresh_state()
    all_events = []

    # ---- Walk every DewPoint row ----
    for i in range(len(dew_rows)):
        unix_t, dt, dp_val = dew_rows[i]
        prefix = f"[{dt}]"

        # -- Gap check --
        if i >= 1:
            gap = int(dew_unix[i] - dew_unix[i - 1])
            if median_gap > 0 and gap > GAP_MULTIPLIER * median_gap:
                msg = f"Sampling gap {gap}s (expected ~{median_gap:.0f}s)"
                ev  = {"check": "sampling_gap", "dt": dt, "level": "alarm", "msg": msg}
                all_events.append(ev)
                if VERBOSE:
                    print(f"{RED}ALARM   {prefix} {msg}{RESET}")
                append_anomaly(column="DewPoint_Gap", anomaly_type="temp",
                               anomaly_level="critical", anomaly_reason=msg,
                               source=str(dp_path))

        # -- Dew-point trough check --
        alarm_msg = update_trough_state(rs, dew_rows, i, median_spacing_s=median_gap)
        if alarm_msg:
            ev = {"check": "dewpoint_trough", "dt": dt, "level": "alarm", "msg": alarm_msg}
            all_events.append(ev)
            if VERBOSE:
                print(f"{RED}ALARM   {prefix} {alarm_msg}{RESET}")
            append_anomaly(column="DewPoint_Trough", anomaly_type="temp",
                           anomaly_level="critical", anomaly_reason=alarm_msg,
                           source=str(dp_path))

        # -- Temperature vs dew-point --
        if temp_lookup:
            def make_get_text(query_unix, tlu):
                def get_text_fn(name):
                    entry = tlu.get(name)
                    if entry is None:
                        return None
                    ua, _, rows = entry
                    row = lookup_at_or_before(ua, rows, query_unix)
                    if row is None:
                        return None
                    ut, rdt, val = row
                    return f"{ut} {rdt.strftime('%Y-%m-%d %H:%M:%S')} {val}"
                return get_text_fn

            get_text = make_get_text(unix_t, temp_lookup)
            events   = check_temperatures_vs_dewpoint(dp_val, get_text, rs,
                                                      silent=True,
                                                      temp_names=found_names)
            for ev in events:
                ev["dt"]    = dt
                ev["check"] = "temp_vs_dewpoint"
                all_events.append(ev)
                if VERBOSE:
                    if ev["level"] == "alarm":
                        is_chiller = _is_chiller_set(ev["sensor"])
                        if is_chiller:
                            print(f"{RED}ALARM   {prefix} {ev['sensor']}: "
                                  f"chiller set temp {ev['temp']:.2f} °C crossed "
                                  f"dew point {ev['dewpoint']:.2f} °C{RESET}")
                        else:
                            print(f"{RED}ALARM   {prefix} {ev['sensor']}: "
                                  f"{ev['temp']:.2f} °C is only {ev['margin']:.2f} °C "
                                  f"above dew point {ev['dewpoint']:.2f} °C "
                                  f"(danger < {TEMP_DEWPOINT_DANGER_C} °C){RESET}")
                    else:
                        print(f"{YELLOW}WARNING {prefix} {ev['sensor']}: "
                              f"{ev['temp']:.2f} °C is only {ev['margin']:.2f} °C "
                              f"above dew point {ev['dewpoint']:.2f} °C "
                              f"(warning < {TEMP_DEWPOINT_WARNING_C} °C){RESET}")

    # ---- SummaryNoise check ----
    if VERBOSE:
        print(f"\n{YELLOW}--- SummaryNoise mean/median check ---{RESET}")
    sn_events = check_summary_noise_files(run_dir, source_tag=str(run_dir))
    for ev in sn_events:
        all_events.append({**ev, "check": "summary_noise_mean_median",
                           "level": ev["level"]})

    # ---- Summary (always printed so user knows replay finished) ----
    n_alarm   = sum(1 for e in all_events if e.get("level") == "alarm")
    n_warning = sum(1 for e in all_events if e.get("level") == "warning")

    print(f"\n{'='*60}")
    print(f"Replay complete for Run {run_number}")
    print(f"  {RED}Alarms  : {n_alarm}{RESET}")
    print(f"  {YELLOW}Warnings: {n_warning}{RESET}")
    if not all_events:
        print(f"  {GREEN}No alarms or warnings would have been raised.{RESET}")
    print(f"  Anomaly log written to: {ANOMALY_JSON_PATH.resolve()}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
USAGE_TEXT = """\
Usage:
  python anamoly_detector.py [--live]
      Start live monitoring (polls every {interval}s).
      --live : print coloured output to terminal and play beep sounds.
               Default (no flag): silent — writes only to anomalies.json.

  python anamoly_detector.py test <run_number> [--live]
      Replay a completed run from disk and log all anomalies that would
      have fired.  Add --live to see coloured terminal output.

Examples:
  python anamoly_detector.py                  # silent live monitoring
  python anamoly_detector.py --live           # verbose live monitoring
  python anamoly_detector.py test 227         # silent replay of run 227
  python anamoly_detector.py test 227 --live  # verbose replay of run 227
""".format(interval=CHECK_INTERVAL_SECONDS)


def parse_args():
    """
    Parse sys.argv and return (mode, run_number_or_None).
    Also sets the global VERBOSE flag.
    """
    global VERBOSE

    args = [a for a in sys.argv[1:]]   # mutable copy

    # Extract --live anywhere in the arg list
    if "--live" in args:
        VERBOSE = True
        args.remove("--live")
    else:
        VERBOSE = False
        # Silence the logging module completely in default mode
        logging.disable(logging.CRITICAL)

    if not args:
        return "live", None

    if len(args) == 2 and args[0] == "test":
        try:
            run_number = int(args[1])
        except ValueError:
            print(f"{RED}Error: run_number must be an integer, got '{args[1]}'{RESET}\n")
            print(USAGE_TEXT)
            sys.exit(1)
        return "replay", run_number

    print(f"{RED}Error: unrecognised arguments: {' '.join(args)}{RESET}\n")
    print(USAGE_TEXT)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    mode, run_number = parse_args()

    if mode == "replay":
        replay_run(run_number)
        return

    # Live mode
    info(f"Starting burn-in monitor (every {CHECK_INTERVAL_SECONDS}s | "
         f"trough threshold {DEWPOINT_THRESHOLD_C} °C | "
         f"startup ignore {STARTUP_IGNORE_MINUTES} min | "
         f"min depth gate {DEWPOINT_MINIMUM_DEPTH_C} °C | "
         f"slope window {SLOPE_WINDOW_MINUTES} min / smoother {SLOPE_SMOOTH_SECONDS} s | "
         f"temp danger {TEMP_DEWPOINT_DANGER_C} °C | "
         f"temp warning {TEMP_DEWPOINT_WARNING_C} °C | "
         f"noise mean/median threshold {SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD} | "
         f"verbose={'yes (--live)' if VERBOSE else 'no (silent)'}")
    while True:
        try:
            poll_once()
        except Exception as e:
            alert(f"Unexpected error while checking: {e}",
                  column="System", source="poll_once")
        time.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
