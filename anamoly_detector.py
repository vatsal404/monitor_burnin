#!/usr/bin/env python3
"""
Burn-in box dashboard monitor.

Runs forever in a loop and checks, every CHECK_INTERVAL_SECONDS:

  1. Is the run directory reachable at all?
     -> if reading either txt file off disk fails continuously for
        UNREACHABLE_THRESHOLD_SECONDS, alarm.

  2. Are the plots actually updating?
     -> reads the "Datetime" panel's txt file ("Updated plots ... at <time>")
        and alarms if that timestamp differs from the local system clock by
        more than DATETIME_DRIFT_THRESHOLD_SECONDS.

  3. Is new DewPoint data actually arriving?
     -> compares DewPoint.txt's newest row timestamp against the
        Datetime.txt timestamp and alarms if they disagree by more than
        TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS.

  4. Did the dew point ever turn around before getting cold enough?
     -> walks the DewPoint series, finds the most recent local minimum
        (trough) and alarms if that trough is above DEWPOINT_THRESHOLD_C.

  5. Temperature vs dew-point checks:

     ALL *Temperature files (including ChillerSetTemperature):
       -> ALARM if temperature <= dew point. No sensor may ever reach or
          cross the dew point. Hard boundary, no margin window.

     FrameTemperature specifically:
       -> ALARM if (frame temp - dew point) < FRAME_TEMP_DEWPOINT_MIN_MARGIN_C.
          Frame must stay at least FRAME_TEMP_DEWPOINT_MIN_MARGIN_C above the
          dew point at all times.

     All other *Temperature files (i.e. not ChillerSet, not Frame):
       -> margin = temperature - dewpoint
          * margin < TEMP_DEWPOINT_DANGER_C  -> ALARM   (condensation risk)
          * margin < TEMP_DEWPOINT_WARNING_C -> WARNING  (getting close)

  6. SummaryNoise JSON analysis:
     -> reads all SummaryNoise_*.json files.  Each file has the structure:
          { "<device_id>": { "<iteration_id>": { "mean": X, "median": Y, ... } } }
        For every iteration, raises a warning if abs(mean - median) exceeds
        SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD.

  7. Has the nitrogen (LN2) supply stopped?
     -> tracks the trailing STAGNATION_WINDOW_MINUTES-minute slope of both
        DewPoint and FrameTemperature. If both are essentially flat at the
        same time (|slope| < STAGNATION_SLOPE_TOLERANCE_C_PER_MIN for the
        whole window), alarms that the nitrogen supply may be off - the
        system should still be actively cooling, so if neither value is
        moving anymore something upstream likely stopped.

        EXCEPTION: FrameTemperature is expected to sit flat at its hold
        points (see FRAME_TEMP_HOLD_POINTS_C, e.g. -35 C and 20 C). If the
        frame is sitting at one of those hold points (within
        FRAME_TEMP_HOLD_TOLERANCE_C), flatness is expected behaviour and is
        NOT treated as nitrogen stagnation.

  8. Did the FrameTemperature reverse direction mid-ramp?
     -> tracks the trailing STAGNATION_WINDOW_MINUTES-minute slope direction
        of FrameTemperature. The frame is expected to ramp monotonically in
        one direction between hold points. If the slope direction flips
        (e.g. was cooling, now warming, or vice versa) while the frame is
        NOT sitting at one of FRAME_TEMP_HOLD_POINTS_C, that's unexpected
        and raises an alarm.

  9. Has FrameTemperature left its allowed absolute range?
     -> ALARM if FrameTemperature ever goes below FRAME_TEMP_ABS_MIN_C or
        above FRAME_TEMP_ABS_MAX_C.

  10. Are consecutive DewPoint samples too far apart? (REPLAY MODE ONLY)
     -> ALARM if the gap between two consecutive DewPoint rows exceeds
        DEWPOINT_MAX_GAP_SECONDS. This check is intentionally NOT run during
        live polling (--live without "test") - live mode already has its
        own staleness detector via UNREACHABLE_THRESHOLD_SECONDS which
        covers the same underlying failure mode (data acquisition stalling).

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

  --debug flag:      Dumps the raw data windows and configuration behind
                     the DewPoint-minima and FrameTemperature-slope-reversal
                     calculations, but ONLY at the moment an alarm actually
                     fires for that check (not on every pass, and not for
                     warnings) - so you can sanity-check *why* an alarm
                     triggered without drowning in output. Each check's
                     config block is printed at most once per run, the
                     first time that check fires an alarm. Works
                     independently of --live.

Anomaly log location
---------------------
  anomalies.json is written INTO the run directory being watched/replayed
  (Current_Run/anomalies.json in live mode, Run_<n>/anomalies.json in test
  mode) rather than the current working directory, so it sits right next
  to the data it was computed from.

  Every check cycle (one live poll, or one full "test" replay) appends a
  record either way: an "ok" status entry if nothing was wrong, or the
  normal warning/critical entries if something was. So the file always
  reflects the outcome of the most recent run, not just a growing list of
  problems.

Cadence (live mode)
--------------------
  Each poll cycle only starts once the previous one has fully finished -
  there's no overlap. The loop waits out whatever's left of
  CHECK_INTERVAL_SECONDS after a cycle finishes; if a cycle itself takes
  longer than that (e.g. a slow disk read), the next cycle starts
  immediately instead of piling up a fixed extra delay on top, so the
  monitor doesn't drift further and further behind real time.

Usage:
  python anamoly_detector.py                        # silent / JSON-only
  python anamoly_detector.py --live                 # verbose + beeps
  python anamoly_detector.py --debug                # silent + debug dumps
  python anamoly_detector.py test <run_number>      # replay, prints results
  python anamoly_detector.py test <run_number> --live  # replay, + beeps
  python anamoly_detector.py test <run_number> --live --debug  # + dumps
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


import numpy as np

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
RUNS_BASE_DIR   = Path("/home/vsinha/remote_server/")
CURRENT_RUN_DIR = RUNS_BASE_DIR / "Current_Run"

# Live mode reads these files straight off disk (no HTTP) - much faster and
# avoids piling up slow/blocking requests when a sensor endpoint is flaky.
DATETIME_TXT_PATH         = CURRENT_RUN_DIR / "Datetime.txt"
DEWPOINT_TXT_PATH         = CURRENT_RUN_DIR / "DewPoint.txt"
TEMPERATURE_PATH_TEMPLATE = str(CURRENT_RUN_DIR) + "/{name}.txt"

# JSON output file for anomalies. This is now set dynamically at startup
# (see set_anomaly_log_target()) to live INSIDE whichever run directory is
# being watched/replayed, instead of a fixed path relative to cwd.
ANOMALY_JSON_PATH = Path("anomalies.json")

CHECK_INTERVAL_SECONDS                  = 60
UNREACHABLE_THRESHOLD_SECONDS           = 5 * 60
DATETIME_DRIFT_THRESHOLD_SECONDS        = 4 * 60
TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS = 4 * 60
DEWPOINT_THRESHOLD_C                    = -35   # alarm if trough is warmer than this

# SummaryNoise mean vs median divergence threshold.
# A warning is raised for any iteration where abs(mean - median) > this value.
SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD = 0.01   # <-- adjust as needed

# Trough gating
STARTUP_IGNORE_MINUTES   = 0
DEWPOINT_MINIMUM_DEPTH_C = 0

# Slope estimation (trough finder)
SLOPE_WINDOW_MINUTES = 20
SLOPE_SMOOTH_SECONDS = 200

# Temperature vs dew-point margins  (NOT applied to ChillerSetTemperature or
# FrameTemperature - those have their own dedicated rules below)
TEMP_DEWPOINT_DANGER_C  = 5   # ALARM   if margin below this
TEMP_DEWPOINT_WARNING_C = 8   # WARNING if margin below this

# FrameTemperature must stay at least this many degrees above the dew point,
# at all times. Hard alarm threshold, no separate warning band.
FRAME_TEMP_DEWPOINT_MIN_MARGIN_C = 4.99   # <-- adjust as needed

# Nitrogen (LN2) stagnation detection: if DewPoint AND FrameTemperature are
# both essentially flat for this many trailing minutes, the nitrogen supply
# may have stopped.
STAGNATION_WINDOW_MINUTES            = 5
STAGNATION_SLOPE_TOLERANCE_C_PER_MIN = 0.02   # <-- adjust as needed

# FrameTemperature "hold points" - temperatures where the frame is expected
# to sit flat on purpose (soak/dwell points). Flatness here is normal, not
# nitrogen stagnation, and a slope-direction reversal here is expected too.
FRAME_TEMP_HOLD_POINTS_C     = [-35, 20]
FRAME_TEMP_HOLD_TOLERANCE_C  = 2

# FrameTemperature absolute allowed range - alarm if the frame ever goes
# outside this band.
FRAME_TEMP_ABS_MIN_C = -36
FRAME_TEMP_ABS_MAX_C = 30

# Consecutive DewPoint sample gap check - REPLAY/TEST MODE ONLY. Not checked
# during live polling; live mode already has its own staleness detector
# (UNREACHABLE_THRESHOLD_SECONDS) covering the same underlying failure mode.
DEWPOINT_MAX_GAP_SECONDS = 60

ALARM_BEEP_COUNT = 10

# ---------------------------------------------------------------------------
# Runtime flags: set by --live / --debug on the command line
# ---------------------------------------------------------------------------
VERBOSE = False   # will be overwritten by parse_args()
DEBUG   = False   # will be overwritten by parse_args()

# When True, ALARM/WARNING lines are always printed to the terminal even
# without --live (beeps still stay gated behind VERBOSE). Set for replay
# ("test") runs so you always see results, not just in the JSON file.
ALWAYS_PRINT_RESULTS = False

# Tracks which debug config blocks have already been printed this run, so
# each check's config is dumped once total (on its first alarm), not once
# per call.
_debug_config_printed = set()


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
# Debug helpers
# ---------------------------------------------------------------------------
def debug_print_config_once(key: str, lines: list):
    """
    Print a labeled config block the first time a given check *alarms*
    under --debug. No-op on every subsequent call for the same key, and a
    complete no-op unless --debug is set. This is called from inside alarm
    branches only (never on warnings, never on ordinary no-anomaly passes).
    """
    if not DEBUG or key in _debug_config_printed:
        return
    _debug_config_printed.add(key)
    print(f"\n{YELLOW}--- DEBUG CONFIG [{key}] (printed once) ---{RESET}")
    for line in lines:
        print(f"  {line}")
    print()


def _debug_dump_dewpoint_window(rows_so_far: list, i: int, window_minutes: float, dt):
    """Dump the raw DewPoint values behind the slope-window calculation
    that fed a trough alarm. Mirrors _dewpoint_window_slice's time-based
    selection exactly, so the dump always matches what the alarm actually
    used. Only called from an alarm branch."""
    if not DEBUG:
        return
    segment, span = _dewpoint_window_slice(rows_so_far, i, window_minutes)
    if segment is None:
        # Shouldn't normally happen here (an alarm implies a valid slope
        # was already computed), but guard anyway for safety.
        return
    values = [round(r[2], 3) for r in segment]
    print(f"{YELLOW}[DEBUG dewpoint_minima] @ {dt} "
          f"window=[{segment[0][1]} .. {segment[-1][1]}] n={len(segment)} "
          f"span={span:.0f}s (target {window_minutes * 60:.0f}s) "
          f"raw_values={values}{RESET}")


def _debug_dump_slope_window(label: str, rows: list, end_idx: int,
                             window_minutes: float, dt):
    """Dump the raw values behind a trailing-window slope calculation
    (used by frame-slope-reversal). Only called from an alarm branch."""
    if not DEBUG or rows is None or end_idx is None:
        return
    end_unix   = rows[end_idx][0]
    start_unix = end_unix - window_minutes * 60
    window_rows = []
    idx = end_idx
    while idx >= 0 and rows[idx][0] >= start_unix:
        window_rows.append(rows[idx])
        idx -= 1
    window_rows.reverse()
    if not window_rows:
        return
    values = [round(r[2], 3) for r in window_rows]
    print(f"{YELLOW}[DEBUG {label}] @ {dt} "
          f"window=[{window_rows[0][1]} .. {window_rows[-1][1]}] "
          f"n={len(window_rows)} raw_values={values}{RESET}")


# ---------------------------------------------------------------------------
# JSON anomaly writer
# ---------------------------------------------------------------------------
# In-memory cache of the anomaly log for the CURRENT target file. Avoids
# re-reading the whole (potentially large) JSON file off disk on every
# single append - that repeated read-modify-write is the main source of
# "lag" on long replay runs with lots of anomalies. We read once (or start
# fresh), keep the list in memory, and only touch disk to write.
_anomaly_log_cache = None
_anomaly_log_cache_path = None


def set_anomaly_log_target(path: Path):
    """
    Point anomaly logging at `path` and (re)load/create the in-memory
    cache for it. Call this once, before any alarms/warnings can fire,
    whenever the target run directory changes (live startup, or at the
    top of each replay_run() call).
    """
    global ANOMALY_JSON_PATH, _anomaly_log_cache, _anomaly_log_cache_path
    ANOMALY_JSON_PATH = path
    _anomaly_log_cache = _read_anomaly_log_from_disk(path)
    _anomaly_log_cache_path = path


def _read_anomaly_log_from_disk(path: Path) -> list:
    if path.exists():
        try:
            with open(path, "r") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def _load_anomaly_log() -> list:
    """Return the in-memory anomaly log, initialising it from disk on
    first use if set_anomaly_log_target() wasn't called explicitly."""
    global _anomaly_log_cache, _anomaly_log_cache_path
    if _anomaly_log_cache is None or _anomaly_log_cache_path != ANOMALY_JSON_PATH:
        _anomaly_log_cache = _read_anomaly_log_from_disk(ANOMALY_JSON_PATH)
        _anomaly_log_cache_path = ANOMALY_JSON_PATH
    return _anomaly_log_cache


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
      "anomaly_level" : str,   # "warning", "critical", or "ok"
                               #   "ok" is a synthetic status record (column
                               #   "Status") appended once per check cycle
                               #   when that cycle found nothing wrong - see
                               #   append_status_ok().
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
    log_data = _load_anomaly_log()   # in-memory, no disk read here
    log_data.append(record)
    ANOMALY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ANOMALY_JSON_PATH, "w") as f:
        json.dump(log_data, f, indent=2)


def flush_anomaly_log():
    """
    Force-write the in-memory anomaly log to disk. Normally a no-op since
    append_anomaly() already writes on every call, but handy to call once
    at the very end of a replay run as a belt-and-braces guarantee.
    """
    if _anomaly_log_cache is None:
        return
    ANOMALY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ANOMALY_JSON_PATH, "w") as f:
        json.dump(_anomaly_log_cache, f, indent=2)


def anomaly_log_length() -> int:
    """Current length of the in-memory anomaly log (used to detect whether
    a check cycle produced any new anomalies)."""
    return len(_load_anomaly_log())


def append_status_ok(source: str = ""):
    """
    Record an explicit "clean" status entry - written every time a check
    cycle (one live poll, or one full replay run) finds NOTHING wrong, so
    anomalies.json always reflects the most recent run's outcome instead
    of only ever growing when something's alarming.
    """
    append_anomaly(
        column="Status",
        anomaly_type="temp",
        anomaly_level="ok",
        anomaly_reason="No anomalies detected in this check cycle.",
        source=source,
    )
    if _printing_enabled():
        print(f"{GREEN}No anomalies detected this cycle.{RESET}", flush=True)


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
# Terminal output prints whenever VERBOSE or ALWAYS_PRINT_RESULTS is set.
# Beeps only ever happen under VERBOSE (--live).
# JSON writing always happens regardless of these flags.
# ---------------------------------------------------------------------------
def _printing_enabled():
    return VERBOSE or ALWAYS_PRINT_RESULTS


def alert(message: str, column: str = "", source: str = ""):
    append_anomaly(
        column=column or "unknown",
        anomaly_type="temp",
        anomaly_level="critical",
        anomaly_reason=message,
        source=source,
    )
    if _printing_enabled():
        print(f"{RED}*** ALARM: {message} ***{RESET}", flush=True)
    beep()


def warn(message: str, column: str = "", source: str = ""):
    append_anomaly(
        column=column or "unknown",
        anomaly_type="temp",
        anomaly_level="warning",
        anomaly_reason=message,
        source=source,
    )
    if _printing_enabled():
        print(f"{YELLOW}*** WARNING: {message} ***{RESET}", flush=True)


def ok(message: str):
    if VERBOSE:
        log.info(f"{GREEN}{message}{RESET}")


def info(message: str):
    if VERBOSE:
        log.info(message)


# ---------------------------------------------------------------------------
# Shared "raise this anomaly" helpers used by the temperature checks
# (keeps the live vs. replay(silent) output paths in one place)
# ---------------------------------------------------------------------------
def _emit_alarm(name: str, message: str, source: str, silent: bool):
    append_anomaly(column=name, anomaly_type="temp",
                   anomaly_level="critical", anomaly_reason=message,
                   source=source)
    if _printing_enabled():
        print(f"{RED}ALARM   {name}: {message}{RESET}", flush=True)
    if VERBOSE:
        beep()


def _emit_warning(name: str, message: str, source: str, silent: bool):
    append_anomaly(column=name, anomaly_type="temp",
                   anomaly_level="warning", anomaly_reason=message,
                   source=source)
    if _printing_enabled():
        print(f"{YELLOW}WARNING {name}: {message}{RESET}", flush=True)


# ---------------------------------------------------------------------------
# fetch / parse
# ---------------------------------------------------------------------------
def read_local_text(path: Path) -> str:
    return path.read_text(errors="replace")


def parse_datetime_txt(text: str) -> datetime:
    m = re.search(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text)
    if not m:
        raise ValueError(f"Could not find a timestamp in Datetime.txt: {text!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")


# Current-format rows: unixtime  "YYYY-MM-DD HH:MM:SS"  value
ROW_RE = re.compile(
    r"(\d+)\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+(-?\d+(?:\.\d+)?)"
)

# Older run directories only logged (UnixTime, Value) - no embedded
# datetime string, often as comma-separated CSV with a header line and
# float-formatted unix timestamps (e.g. "1760254241.0,-37.4"). Used as a
# fallback when ROW_RE finds nothing. Tolerant of tabs/spaces/commas as
# separators and CRLF line endings; the \d{9,} requirement (timestamps
# after ~2001) keeps it from matching a non-numeric header line.
ROW_RE_UNIX_ONLY = re.compile(
    r"(\d{9,}(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)"
)


def parse_timeseries_txt(text: str):
    """Returns [(unixtime, datetime, value), ...] sorted oldest->newest.

    Supports two on-disk formats:
      - 3-column: unixtime  "YYYY-MM-DD HH:MM:SS"  value   (current format)
      - 2-column: unixtime,value  (older runs - CSV, possibly with a header
        line and float-formatted unix timestamps). Datetime is derived from
        the unixtime instead of being read off disk.
    """
    rows = []
    for m in ROW_RE.finditer(text):
        rows.append((
            int(m.group(1)),
            datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S"),
            float(m.group(3)),
        ))

    if not rows:
        for m in ROW_RE_UNIX_ONLY.finditer(text):
            unix_t = int(float(m.group(1)))   # tolerate "1760254241.0"
            rows.append((
                unix_t,
                datetime.fromtimestamp(unix_t),   # derived, not parsed
                float(m.group(2)),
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


def _is_frame_temp(name: str) -> bool:
    """True when the sensor stem refers to the frame temperature."""
    return "frame" in name.lower()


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
        "last_min_alarm_unixtime":  None,
        "current_cycle_min":        float("inf"),
        "current_cycle_min_time":   None,
        "previous_slope":           None,
        "run_start_unix":           None,
        "reached_min_depth":        False,
        # per-sensor alarm state  {name: {"alarm": bool, "warn": bool}}
        "temp_states":              {},
        # LN2 stagnation alarm state
        "nitrogen_stagnation":      {"alarm": False},
        # FrameTemperature slope-direction-reversal alarm state
        "frame_slope_reversal":     {"prev_sign": None, "alarm": False,
                                      "extreme_value": None, "leg_start_idx": None},
        # FrameTemperature absolute-range alarm state
        "frame_abs_range":          {"alarm": False},
        # DewPoint sample-gap alarm state (replay-mode only)
        "dewpoint_gap":             {"alarm": False},
    }


state = fresh_state()


# ---------------------------------------------------------------------------
# live-mode check helpers
# ---------------------------------------------------------------------------
def handle_unreachable(err: Exception):
    now = datetime.now()
    if state["unreachable_since"] is None:
        state["unreachable_since"] = now
        info(f"Run directory unreadable ({err}). Starting "
             f"{UNREACHABLE_THRESHOLD_SECONDS}s grace period.")
        return
    downtime = (now - state["unreachable_since"]).total_seconds()
    if downtime >= UNREACHABLE_THRESHOLD_SECONDS:
        if not state["unreachable_alarm_raised"]:
            alert(f"Run directory has been unreadable for {downtime:.0f}s: {err}",
                  column="Dashboard", source=str(CURRENT_RUN_DIR))
        state["unreachable_alarm_raised"] = True
    else:
        info(f"Run directory still unreadable ({downtime:.0f}s so far): {err}")


def handle_reachable():
    if state["unreachable_since"] is not None:
        downtime = (datetime.now() - state["unreachable_since"]).total_seconds()
        if state["unreachable_alarm_raised"]:
            ok(f"Run directory readable again after {downtime:.0f}s of downtime.")
        state["unreachable_since"] = None
        state["unreachable_alarm_raised"] = False


def check_datetime_drift(last_update: datetime):
    drift = abs((datetime.now() - last_update).total_seconds())
    if drift > DATETIME_DRIFT_THRESHOLD_SECONDS:
        if not state["datetime_drift_alarm"]:
            alert(f"Datetime.txt time ({last_update}) differs from system clock "
                  f"by {drift:.0f}s (> {DATETIME_DRIFT_THRESHOLD_SECONDS}s).",
                  column="Datetime", source=str(DATETIME_TXT_PATH))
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
                  column="DewPoint", source=str(DEWPOINT_TXT_PATH))
        state["timestamp_mismatch_alarm"] = True
    else:
        if state["timestamp_mismatch_alarm"]:
            ok("DewPoint.txt and Datetime.txt timestamps back in sync.")
        state["timestamp_mismatch_alarm"] = False
        info(f"DewPoint.txt and Datetime.txt timestamps agree - OK")


# ---------------------------------------------------------------------------
# DewPoint sample-gap check (REPLAY / TEST MODE ONLY)
# ---------------------------------------------------------------------------
def check_dewpoint_gap(rows: list, i: int, s: dict, source: str = "",
                       silent: bool = False):
    """
    Alarm if the gap between consecutive DewPoint rows[i-1] and rows[i]
    exceeds DEWPOINT_MAX_GAP_SECONDS.

    NOTE: this check is only ever called from replay_run(). It is
    deliberately NOT wired into poll_once() / live polling - live mode
    already has an equivalent staleness detector via
    handle_unreachable()/UNREACHABLE_THRESHOLD_SECONDS.
    """
    if i == 0:
        return None
    gap_state = s.setdefault("dewpoint_gap", {"alarm": False})
    prev_unix, prev_dt, _ = rows[i - 1]
    unix_t, dt, _         = rows[i]
    gap = unix_t - prev_unix

    if gap > DEWPOINT_MAX_GAP_SECONDS:
        msg = (f"DewPoint gap of {gap:.0f}s between {prev_dt} and {dt} "
               f"exceeds max allowed gap of {DEWPOINT_MAX_GAP_SECONDS}s.")
        if not gap_state["alarm"]:
            _emit_alarm("DewPoint_Gap", msg, source, silent)
            debug_print_config_once("dewpoint_gap", [
                f"DEWPOINT_MAX_GAP_SECONDS = {DEWPOINT_MAX_GAP_SECONDS}",
            ])
            if DEBUG:
                print(f"{YELLOW}[DEBUG dewpoint_gap] prev=({prev_dt}, unix={prev_unix}) "
                      f"cur=({dt}, unix={unix_t}) gap={gap:.0f}s{RESET}")
        gap_state["alarm"] = True
        return {"check": "dewpoint_gap", "dt": dt, "level": "alarm",
                "gap_seconds": gap, "msg": msg}

    gap_state["alarm"] = False
    return None


# ---------------------------------------------------------------------------
# Core trough logic
# ---------------------------------------------------------------------------
def _dewpoint_window_slice(rows_so_far: list, i: int, window_minutes: float):
    """
    Return (segment, span_seconds) for the trailing `window_minutes` of
    ACTUAL ELAPSED TIME ending at rows_so_far[i], walking backward by
    timestamp rather than by a fixed point count.

    This replaces the old approach of converting minutes -> a point count
    via one global median sample spacing for the whole file. That approach
    silently breaks when local sample density differs from the file-wide
    average (e.g. a bursty/duplicate-timestamp stretch), producing a
    window that covers far less real time than SLOPE_WINDOW_MINUTES
    intends. Walking back by real timestamps makes the window always
    time-correct regardless of local sampling density.

    Returns (None, None) if there isn't enough history yet.
    """
    if i < 2:
        return None, None
    end_unix   = rows_so_far[i][0]
    start_unix = end_unix - window_minutes * 60
    start = i
    while start > 0 and rows_so_far[start - 1][0] >= start_unix:
        start -= 1
    segment = rows_so_far[start: i + 1]
    if len(segment) < 3:
        return None, None
    span = segment[-1][0] - segment[0][0]
    # Require the window to actually cover most of the intended time span -
    # avoids computing a "15-minute" slope off of e.g. 30s of data early in
    # a run, right after a gap, or during a sparse stretch. Mirrors the
    # same 0.8 threshold already used by _recent_slope_per_minute_indexed.
    if span < window_minutes * 60 * 0.8:
        return None, None
    return segment, span


def _slope_for_window(rows_so_far: list, i: int,
                      window_minutes: float = SLOPE_WINDOW_MINUTES) -> float | None:
    """
    Linear-regression slope over the trailing `window_minutes` of actual
    elapsed time ending at rows_so_far[i] (time-based window - see
    _dewpoint_window_slice). Smoothing kernel size is derived from the
    LOCAL average spacing within this specific window, not a file-wide
    average, so it stays correct even when local density varies.
    """
    segment, span = _dewpoint_window_slice(rows_so_far, i, window_minutes)
    if segment is None:
        return None

    y = np.array([r[2] for r in segment], dtype=np.float64)
    if SLOPE_SMOOTH_SECONDS > 0 and len(segment) > 1:
        local_spacing = span / (len(segment) - 1)
        if local_spacing > 0:
            smooth_pts = max(1, int(round(SLOPE_SMOOTH_SECONDS / local_spacing)))
            if 2 <= smooth_pts < len(y):
                kernel = np.ones(smooth_pts, dtype=np.float64) / smooth_pts
                y = np.convolve(y, kernel, mode="valid")
    if len(y) < 2:
        return None
    x     = np.arange(len(y), dtype=np.float64)
    slope = float(np.polyfit(x, y, 1)[0])
    return slope


def update_trough_state(s: dict, rows_so_far: list, i: int):
    """
    NOTE: no longer takes a median_spacing_s argument. The slope window is
    now selected by actual elapsed time (see _dewpoint_window_slice), so
    there's no global spacing estimate to divide by, and no separate
    point-count "enough history yet?" precheck is needed - _slope_for_window
    already returns None whenever the trailing SLOPE_WINDOW_MINUTES of real
    time isn't yet covered (e.g. early in a run, or right after a gap).
    """
    unix_t, dt, dp_val = rows_so_far[i]
    if s["run_start_unix"] is None:
        s["run_start_unix"] = unix_t
    if dp_val < DEWPOINT_MINIMUM_DEPTH_C:
        s["reached_min_depth"] = True

    slope = _slope_for_window(rows_so_far, i, window_minutes=SLOPE_WINDOW_MINUTES)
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
                    # --- DEBUG: dump config + raw window, alarm-only ---
                    debug_print_config_once("dewpoint_minima", [
                        f"SLOPE_WINDOW_MINUTES = {SLOPE_WINDOW_MINUTES}",
                        f"SLOPE_SMOOTH_SECONDS = {SLOPE_SMOOTH_SECONDS}",
                        f"DEWPOINT_THRESHOLD_C = {DEWPOINT_THRESHOLD_C}",
                        f"STARTUP_IGNORE_MINUTES = {STARTUP_IGNORE_MINUTES}",
                        f"DEWPOINT_MINIMUM_DEPTH_C = {DEWPOINT_MINIMUM_DEPTH_C}",
                    ])
                    _debug_dump_dewpoint_window(rows_so_far, i, SLOPE_WINDOW_MINUTES, dt)
        s["current_cycle_min"]      = float("inf")
        s["current_cycle_min_time"] = None
    s["previous_slope"] = slope
    return alarm_msg


def _estimate_spacing(rows: list) -> float:
    if len(rows) < 2:
        return 8.0
    gaps = [rows[j + 1][0] - rows[j][0] for j in range(min(len(rows) - 1, 500))]
    positive_gaps = [g for g in gaps if g > 0]
    return float(np.median(positive_gaps)) if positive_gaps else 8.0


def check_dewpoint_minimum(rows):
    # update_trough_state now self-gates on real elapsed time (see
    # _dewpoint_window_slice) - it simply returns None if the trailing
    # SLOPE_WINDOW_MINUTES of actual wall-clock history isn't covered yet,
    # so no separate point-count precheck is needed here anymore.
    msg = update_trough_state(state, rows, len(rows) - 1)
    if msg:
        alert(msg, column="DewPoint_Trough", source=str(DEWPOINT_TXT_PATH))
    spacing = _estimate_spacing(rows)   # informational only, for the log line below
    info(f"Current DewPoint={rows[-1][2]:.2f} °C | "
         f"slope window={SLOPE_WINDOW_MINUTES} min (time-based, ~{spacing:.1f}s local avg spacing) | "
         f"reached_min_depth={state['reached_min_depth']}")


# ---------------------------------------------------------------------------
# FrameTemperature hold-point helper
# ---------------------------------------------------------------------------
def _near_frame_hold_point(value: float,
                           points=FRAME_TEMP_HOLD_POINTS_C,
                           tol: float = FRAME_TEMP_HOLD_TOLERANCE_C) -> bool:
    """True if `value` is within `tol` of any of FrameTemperature's expected
    hold points (e.g. -35 C or 20 C), where sitting flat / reversing slope
    is expected behaviour rather than an anomaly."""
    if value is None:
        return False
    return any(abs(value - p) <= tol for p in points)


# ---------------------------------------------------------------------------
# Nitrogen (LN2) stagnation detection
# ---------------------------------------------------------------------------
def _recent_slope_per_minute(rows: list, window_minutes: float):
    """Slope (°C/min) of `rows` over the trailing `window_minutes`, as of the last row."""
    if not rows:
        return None
    return _recent_slope_per_minute_indexed(rows, len(rows) - 1, window_minutes)


def _recent_slope_per_minute_indexed(rows: list, end_idx: int, window_minutes: float):
    """
    Linear-regression slope (°C/min) of `rows` over the trailing `window_minutes`
    ending at rows[end_idx]. Returns None if there isn't enough history yet to
    actually cover ~window_minutes (avoids false "stagnant" reads at run start,
    and keeps this O(window size) instead of O(n) regardless of how far into
    a big replay run we are).
    """
    if rows is None or end_idx < 2 or end_idx >= len(rows):
        return None
    end_unix   = rows[end_idx][0]
    start_unix = end_unix - window_minutes * 60
    window_rows = []
    idx = end_idx
    while idx >= 0 and rows[idx][0] >= start_unix:
        window_rows.append(rows[idx])
        idx -= 1
    window_rows.reverse()
    if len(window_rows) < 3:
        return None
    span = window_rows[-1][0] - window_rows[0][0]
    if span < window_minutes * 60 * 0.8:
        return None
    x = np.array([r[0] for r in window_rows], dtype=np.float64)
    y = np.array([r[2] for r in window_rows], dtype=np.float64)
    slope_per_sec = float(np.polyfit(x - x[0], y, 1)[0])
    return slope_per_sec * 60.0


def check_nitrogen_stagnation(dew_slope: float, frame_slope: float, s: dict, dt,
                              dew_val: float | None = None,
                              frame_val: float | None = None,
                              dew_source: str = "", frame_source: str = "",
                              silent: bool = False):
    """
    If BOTH DewPoint and FrameTemperature have been essentially flat
    (|slope| < STAGNATION_SLOPE_TOLERANCE_C_PER_MIN) over the trailing
    STAGNATION_WINDOW_MINUTES minutes, the LN2 (nitrogen) feed may have
    stopped - neither value should be sitting still while the box is
    actively cooling.

    EXCEPTION: if FrameTemperature is currently sitting at one of its
    expected hold points (FRAME_TEMP_HOLD_POINTS_C, e.g. -35 C or 20 C,
    within FRAME_TEMP_HOLD_TOLERANCE_C), being flat is expected/by design,
    so no nitrogen-stagnation alarm is raised.

    dew_val / frame_val are the current (latest) readings, included in the
    alarm message purely for context - they aren't part of the stagnation
    test itself (the slopes are), except for the hold-point exception above.
    """
    ts_state = s.setdefault("nitrogen_stagnation", {"alarm": False})

    stagnant = (abs(dew_slope) < STAGNATION_SLOPE_TOLERANCE_C_PER_MIN and
                abs(frame_slope) < STAGNATION_SLOPE_TOLERANCE_C_PER_MIN)

    # FrameTemperature parked at an expected hold point - flatness here is
    # by design, not a sign the nitrogen supply stopped.
    if stagnant and _near_frame_hold_point(frame_val):
        if ts_state["alarm"]:
            ok(f"FrameTemperature flat at hold point ({frame_val:.2f} °C) - "
               f"not treating as nitrogen stagnation.")
        ts_state["alarm"] = False
        return None

    if not stagnant:
        if ts_state["alarm"]:
            ok("DewPoint / FrameTemperature moving again - nitrogen flow looks OK.")
        ts_state["alarm"] = False
        return None

    dew_val_str   = f"{dew_val:.2f} °C" if dew_val is not None else "n/a"
    frame_val_str = f"{frame_val:.2f} °C" if frame_val is not None else "n/a"

    msg = (f"DewPoint ({dew_val_str}, slope {dew_slope:+.3f} °C/min) and "
           f"FrameTemperature ({frame_val_str}, slope {frame_slope:+.3f} °C/min) "
           f"have both been flat for the past {STAGNATION_WINDOW_MINUTES} min "
           f"(tolerance {STAGNATION_SLOPE_TOLERANCE_C_PER_MIN} °C/min) - "
           f"nitrogen supply may be off.")

    if not ts_state["alarm"]:
        _emit_alarm("Nitrogen", msg, f"{dew_source} | {frame_source}", silent)
    ts_state["alarm"] = True

    return {"check": "nitrogen_stagnation", "dt": dt, "level": "alarm",
            "dew_slope": dew_slope, "frame_slope": frame_slope, "msg": msg}


def _slope_sign(slope: float, eps: float = STAGNATION_SLOPE_TOLERANCE_C_PER_MIN) -> int:
    """+1 rising, -1 falling, 0 essentially flat (within stagnation tolerance)."""
    if slope > eps:
        return 1
    if slope < -eps:
        return -1
    return 0


def check_frame_slope_reversal(frame_slope: float, frame_val: float, s: dict, dt,
                               source: str = "", silent: bool = False,
                               rows: list | None = None, end_idx: int | None = None):
    """
    FrameTemperature is expected to ramp monotonically in one direction
    (all the way cooling, or all the way warming) between hold points. If
    the trailing STAGNATION_WINDOW_MINUTES-minute slope direction flips
    (rising -> falling or falling -> rising) while the frame did NOT
    actually turn around near one of FRAME_TEMP_HOLD_POINTS_C (within
    FRAME_TEMP_HOLD_TOLERANCE_C), that's an unexpected reversal and raises
    an alarm.

    IMPORTANT - hold-point check uses the true turning-point extremum, not
    the current (lagged) reading, and computes it by DIRECTLY SCANNING the
    raw data rather than incrementally tracking a running value:

    The reversal itself is only detected once the trailing
    STAGNATION_WINDOW_MINUTES-minute slope flips sign, so detection always
    lags the real physical turn by several minutes - by the time it's
    confirmed, frame_val has typically moved well past the actual
    peak/trough (e.g. turned around at 19.46 C near the 20 C hold point,
    but not confirmed until it's cooled to 17.2 C).

    An earlier version of this function tried to track the running
    peak/trough incrementally, updating it only on calls where the
    per-sample sign matched the established direction. That's fragile:
    real sensor data has jitter/duplicate readings, and a single spurious
    sign flip (or a long stretch where the trailing slope reads as "flat"
    due to noise, even while the true underlying trend continues) could
    reset or freeze the tracker far from the true extremum, corrupting the
    hold-point check with a stale/wrong value (observed in practice: a
    tracked "turn_value" of -28 C when the actual trough was -35.04 C).

    This version instead remembers the ROW INDEX where the current leg
    began (`leg_start_idx`) and, at the moment a reversal is confirmed,
    directly scans rows[leg_start_idx : end_idx] with min()/max() to get
    the true extremum for that leg. This is immune to noisy per-sample
    sign classification, since it doesn't depend on every intermediate
    sample being correctly classified - it just reads the real data.

    Requires `rows`/`end_idx` (the raw FrameTemperature series and the
    index of the current sample within it) to use the robust scan; falls
    back to the older incremental estimate if they aren't supplied (they
    always are supplied by both poll_once() and replay_run() in this
    codebase, so the fallback is a safety net, not the normal path).
    """
    rv_state = s.setdefault("frame_slope_reversal",
                            {"prev_sign": None, "alarm": False,
                             "extreme_value": None, "leg_start_idx": None})

    if frame_slope is None:
        return None

    sign = _slope_sign(frame_slope)

    # Flat readings don't tell us a direction - don't update prev_sign off
    # of them, just wait for the next clearly-signed reading.
    if sign == 0:
        return None

    prev_sign = rv_state["prev_sign"]

    # Fallback incremental tracker (only used if rows/end_idx unavailable).
    if prev_sign is None or sign == prev_sign:
        if rv_state["extreme_value"] is None:
            rv_state["extreme_value"] = frame_val
        elif sign > 0:
            rv_state["extreme_value"] = max(rv_state["extreme_value"], frame_val)
        else:
            rv_state["extreme_value"] = min(rv_state["extreme_value"], frame_val)

    # Remember where this leg started (first sample we ever see, or right
    # after the last confirmed reversal - reset below).
    if rv_state["leg_start_idx"] is None and end_idx is not None:
        rv_state["leg_start_idx"] = end_idx

    event = None
    if prev_sign is not None and prev_sign != 0 and sign != prev_sign:
        # Direction changed. Determine the true turning point.
        turn_value = None
        if rows is not None and end_idx is not None and rv_state["leg_start_idx"] is not None:
            leg_rows = rows[rv_state["leg_start_idx"]: end_idx]  # up to (not incl.) the new leg's first sample
            if leg_rows:
                leg_vals = [r[2] for r in leg_rows]
                turn_value = max(leg_vals) if prev_sign > 0 else min(leg_vals)
        if turn_value is None:
            # Fallback: no raw series available - use the incremental estimate.
            turn_value = rv_state["extreme_value"] if rv_state["extreme_value"] is not None else frame_val

        if _near_frame_hold_point(turn_value):
            # Expected: ramp reversing right at a hold point (e.g. peaked
            # near 20 C, or bottomed out near -35 C, and is now heading
            # the other way).
            if rv_state["alarm"]:
                ok(f"FrameTemperature slope reversed at hold point "
                   f"(turned near {turn_value:.2f} °C, now at {frame_val:.2f} °C) "
                   f"- expected, clearing alarm.")
            rv_state["alarm"] = False
        else:
            msg = (f"FrameTemperature slope direction changed unexpectedly "
                   f"({'falling' if prev_sign < 0 else 'rising'} -> "
                   f"{'falling' if sign < 0 else 'rising'}); turned around near "
                   f"{turn_value:.2f} °C (now at {frame_val:.2f} °C), which is not "
                   f"one of the expected hold points {FRAME_TEMP_HOLD_POINTS_C} "
                   f"(+/- {FRAME_TEMP_HOLD_TOLERANCE_C} °C).")
            if not rv_state["alarm"]:
                _emit_alarm("FrameTemperature_SlopeReversal", msg, source, silent)
                # --- DEBUG: dump config + raw window, alarm-only ---
                debug_print_config_once("frame_slope_reversal", [
                    f"STAGNATION_WINDOW_MINUTES = {STAGNATION_WINDOW_MINUTES}",
                    f"STAGNATION_SLOPE_TOLERANCE_C_PER_MIN = {STAGNATION_SLOPE_TOLERANCE_C_PER_MIN}",
                    f"FRAME_TEMP_HOLD_POINTS_C = {FRAME_TEMP_HOLD_POINTS_C}",
                    f"FRAME_TEMP_HOLD_TOLERANCE_C = {FRAME_TEMP_HOLD_TOLERANCE_C}",
                    "Hold-point check uses turn_value = min()/max() of the raw "
                    "FrameTemperature readings directly scanned over the entire "
                    "current leg (since the last confirmed reversal), not an "
                    "incrementally-tracked value - see function docstring.",
                ])
                if DEBUG:
                    leg_n = (end_idx - rv_state["leg_start_idx"]) if (end_idx is not None and rv_state["leg_start_idx"] is not None) else None
                    print(f"{YELLOW}[DEBUG frame_slope_reversal] @ {dt} "
                          f"turn_value={turn_value:.3f}°C (scanned over {leg_n} pts since leg start) "
                          f"frame_val={frame_val:.3f}°C (at detection, lagged) "
                          f"frame_slope={frame_slope:+.4f}°C/min "
                          f"prev_sign={prev_sign:+d} new_sign={sign:+d}{RESET}")
                    _debug_dump_slope_window("frame_slope_reversal", rows, end_idx,
                                             STAGNATION_WINDOW_MINUTES, dt)
            rv_state["alarm"] = True
            event = {"check": "frame_slope_reversal", "dt": dt, "level": "alarm",
                     "frame_val": frame_val, "turn_value": turn_value,
                     "frame_slope": frame_slope, "msg": msg}

        # Start fresh for the new leg.
        rv_state["extreme_value"] = frame_val
        rv_state["leg_start_idx"] = end_idx

    rv_state["prev_sign"] = sign
    return event


def check_frame_absolute_range(frame_val: float, s: dict, dt,
                               source: str = "", silent: bool = False):
    """
    FrameTemperature must always stay within
    [FRAME_TEMP_ABS_MIN_C, FRAME_TEMP_ABS_MAX_C]. Alarms if it ever crosses
    either boundary.
    """
    ar_state = s.setdefault("frame_abs_range", {"alarm": False})

    if frame_val is None:
        return None

    out_of_range = frame_val < FRAME_TEMP_ABS_MIN_C or frame_val > FRAME_TEMP_ABS_MAX_C

    if not out_of_range:
        if ar_state["alarm"]:
            ok(f"FrameTemperature back within allowed range "
               f"[{FRAME_TEMP_ABS_MIN_C}, {FRAME_TEMP_ABS_MAX_C}] °C "
               f"({frame_val:.2f} °C).")
        ar_state["alarm"] = False
        return None

    msg = (f"FrameTemperature {frame_val:.2f} °C is outside the allowed range "
           f"[{FRAME_TEMP_ABS_MIN_C}, {FRAME_TEMP_ABS_MAX_C}] °C.")
    if not ar_state["alarm"]:
        _emit_alarm("FrameTemperature_AbsRange", msg, source, silent)
    ar_state["alarm"] = True
    return {"check": "frame_absolute_range", "dt": dt, "level": "alarm",
            "frame_val": frame_val, "msg": msg}


# ---------------------------------------------------------------------------
# Temperature vs dew-point checks
# ---------------------------------------------------------------------------
def _check_temperature_sensor(name: str, temp_C: float, dewpoint_C: float,
                              dt, ts_state: dict, source: str,
                              silent: bool) -> dict | None:
    """
    Universal + per-sensor dew-point safety checks.

    Rule 1 (every *Temperature sensor, including ChillerSet):
      No sensor may ever reach or cross the dew point.
      -> ALARM if temp_C <= dewpoint_C. Hard boundary, no margin window.

    Rule 2 (FrameTemperature only):
      Frame must stay at least FRAME_TEMP_DEWPOINT_MIN_MARGIN_C above the
      dew point at all times.
      -> ALARM if margin < FRAME_TEMP_DEWPOINT_MIN_MARGIN_C.

    Rule 3 (everything else - not ChillerSet, not Frame):
      Standard margin bands.
      -> ALARM   if margin < TEMP_DEWPOINT_DANGER_C
      -> WARNING if margin < TEMP_DEWPOINT_WARNING_C

    Returns an event dict (with a ready-to-print "msg") or None.
    """
    margin = temp_C - dewpoint_C

    # ---- Rule 1: hard crossing boundary, applies to every sensor ----
    if margin <= 0:
        msg = (f"{name}: temperature {temp_C:.2f} °C has reached or crossed "
               f"the dew point ({dewpoint_C:.2f} °C). Condensation risk!")
        if not ts_state["alarm"]:
            _emit_alarm(name, msg, source, silent)
        ts_state["alarm"] = True
        ts_state["warn"]  = True
        return {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
                "margin": margin, "level": "alarm", "dt": dt, "msg": msg}

    # ---- Rule 2: FrameTemperature-specific minimum margin ----
    if _is_frame_temp(name):
        if margin < FRAME_TEMP_DEWPOINT_MIN_MARGIN_C:
            msg = (f"{name}: {temp_C:.2f} °C is only {margin:.2f} °C above "
                   f"dew point {dewpoint_C:.2f} °C (must stay >= "
                   f"{FRAME_TEMP_DEWPOINT_MIN_MARGIN_C} °C). Condensation risk!")
            if not ts_state["alarm"]:
                _emit_alarm(name, msg, source, silent)
            ts_state["alarm"] = True
            ts_state["warn"]  = True
            return {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
                    "margin": margin, "level": "alarm", "dt": dt, "msg": msg}
        if ts_state["alarm"] or ts_state["warn"]:
            ok(f"{name}: margin back to {margin:.2f} °C above dew point - OK")
        ts_state["alarm"] = False
        ts_state["warn"]  = False
        return None

    # ---- ChillerSetTemperature: rule 1 above already covers it fully ----
    if _is_chiller_set(name):
        if ts_state["alarm"] or ts_state["warn"]:
            ok(f"{name}: back above dew point {dewpoint_C:.2f} °C - OK")
        ts_state["alarm"] = False
        ts_state["warn"]  = False
        return None

    # ---- Rule 3: everyone else gets the standard margin bands ----
    if margin < TEMP_DEWPOINT_DANGER_C:
        msg = (f"{name}: {temp_C:.2f} °C is only {margin:.2f} °C above "
               f"dew point {dewpoint_C:.2f} °C "
               f"(danger threshold = {TEMP_DEWPOINT_DANGER_C} °C). "
               f"Condensation risk!")
        if not ts_state["alarm"]:
            _emit_alarm(name, msg, source, silent)
        ts_state["alarm"] = True
        ts_state["warn"]  = True
        return {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
                "margin": margin, "level": "alarm", "dt": dt, "msg": msg}

    if margin < TEMP_DEWPOINT_WARNING_C:
        msg = (f"{name}: {temp_C:.2f} °C is only {margin:.2f} °C above "
               f"dew point {dewpoint_C:.2f} °C "
               f"(warning threshold = {TEMP_DEWPOINT_WARNING_C} °C). "
               f"Getting close.")
        if not ts_state["warn"]:
            _emit_warning(name, msg, source, silent)
        ts_state["alarm"] = False
        ts_state["warn"]  = True
        return {"sensor": name, "temp": temp_C, "dewpoint": dewpoint_C,
                "margin": margin, "level": "warning", "dt": dt, "msg": msg}

    if ts_state["alarm"] or ts_state["warn"]:
        ok(f"{name}: margin back to {margin:.2f} °C above dew point - OK")
    ts_state["alarm"] = False
    ts_state["warn"]  = False
    return None


def check_temperatures_vs_dewpoint(dewpoint_C: float, get_text_fn, s: dict,
                                   silent: bool = False,
                                   temp_names: list[str] | None = None):
    """
    Iterate over all temperature sensors and apply _check_temperature_sensor.

    get_text_fn(name) -> raw text string or None.
    silent=True suppresses the "back to OK" chatter (used in replay inner
    loops) - alarms/warnings themselves always print per _printing_enabled().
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
        source        = TEMPERATURE_PATH_TEMPLATE.format(name=name)

        ev = _check_temperature_sensor(name, temp_C, dewpoint_C, dt,
                                       ts_state, source, silent)
        if ev is not None:
            events.append(ev)

    return events


# ---------------------------------------------------------------------------
# Live poll
# ---------------------------------------------------------------------------
def poll_once():
    poll_start = time.time()
    cycle_start_len = anomaly_log_length()

    try:
        datetime_text = read_local_text(DATETIME_TXT_PATH)
        dewpoint_text = read_local_text(DEWPOINT_TXT_PATH)
    except OSError as e:
        handle_unreachable(e)
        return

    handle_reachable()

    last_update = parse_datetime_txt(datetime_text)
    check_datetime_drift(last_update)

    rows = parse_timeseries_txt(dewpoint_text)
    if not rows:
        alert("DewPoint.txt returned no parsable rows.",
              column="DewPoint", source=str(DEWPOINT_TXT_PATH))
        return

    check_timestamp_consistency(last_update, rows[-1])
    check_dewpoint_minimum(rows)
    # NOTE: check_dewpoint_gap() is intentionally NOT called here - it's
    # replay/test-mode only. See its docstring / the config comment above
    # DEWPOINT_MAX_GAP_SECONDS for why.

    current_dewpoint = rows[-1][2]
    temp_names       = discover_temperature_names_live()

    def live_get_text(name):
        path = Path(TEMPERATURE_PATH_TEMPLATE.format(name=name))
        info(f"  Reading {name}.txt ...")
        t0 = time.time()
        try:
            text = read_local_text(path)
            info(f"  Reading {name}.txt ... done ({time.time() - t0:.2f}s)")
            return text
        except OSError as e:
            info(f"  Could not read {name}.txt after {time.time() - t0:.2f}s: {e}")
            return None

    check_temperatures_vs_dewpoint(current_dewpoint, live_get_text, state,
                                   temp_names=temp_names)

    # -- Nitrogen (LN2) stagnation check: DewPoint + FrameTemperature both flat --
    dew_slope    = _recent_slope_per_minute(rows, STAGNATION_WINDOW_MINUTES)
    frame_name   = next((n for n in temp_names if _is_frame_temp(n)), None)
    frame_slope  = None
    frame_val    = None
    frame_source = ""
    frame_rows   = None
    if frame_name:
        frame_text = live_get_text(frame_name)
        if frame_text:
            frame_rows = parse_timeseries_txt(frame_text)
            if frame_rows:
                frame_slope  = _recent_slope_per_minute(frame_rows, STAGNATION_WINDOW_MINUTES)
                frame_val    = frame_rows[-1][2]
                frame_source = TEMPERATURE_PATH_TEMPLATE.format(name=frame_name)
    if dew_slope is not None and frame_slope is not None:
        check_nitrogen_stagnation(dew_slope, frame_slope, state, last_update,
                                  dew_val=current_dewpoint, frame_val=frame_val,
                                  dew_source=str(DEWPOINT_TXT_PATH),
                                  frame_source=frame_source)

    # -- FrameTemperature slope-direction reversal check --
    if frame_slope is not None and frame_val is not None:
        f_end_idx = (len(frame_rows) - 1) if frame_rows else None
        check_frame_slope_reversal(frame_slope, frame_val, state, last_update,
                                   source=frame_source,
                                   rows=frame_rows, end_idx=f_end_idx)

    # -- FrameTemperature absolute range check --
    if frame_val is not None:
        check_frame_absolute_range(frame_val, state, last_update,
                                   source=frame_source)

    check_summary_noise_files(CURRENT_RUN_DIR, source_tag=str(CURRENT_RUN_DIR))

    if anomaly_log_length() == cycle_start_len:
        append_status_ok(source=str(CURRENT_RUN_DIR))

    info(f"Poll cycle complete in {time.time() - poll_start:.2f}s")


# ---------------------------------------------------------------------------
# REPLAY mode  (fast — O(n log n) overall)
# ---------------------------------------------------------------------------
def replay_run(run_number: int):
    run_dir = RUNS_BASE_DIR / f"Run_{run_number}"
    if not run_dir.exists():
        print(f"{RED}Error: Run directory not found: {run_dir}{RESET}")
        sys.exit(1)

    # Anomaly log for this replay lives inside the run directory itself,
    # e.g. Run_227/anomalies.json - right next to the data it came from.
    set_anomaly_log_target(run_dir / "anomalies.json")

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

    # NOTE: no longer need a file-wide median sample-spacing estimate here -
    # update_trough_state's slope window is now time-based (see
    # _dewpoint_window_slice), so there's nothing to divide by and no
    # ZeroDivisionError risk from duplicate/zero-gap timestamps.

    frame_name_replay = next((n for n in found_names if _is_frame_temp(n)), None)

    rs         = fresh_state()
    all_events = []

    # ---- Walk every DewPoint row ----
    for i in range(len(dew_rows)):
        unix_t, dt, dp_val = dew_rows[i]
        prefix = f"[{dt}]"

        # -- Dew-point trough check --
        alarm_msg = update_trough_state(rs, dew_rows, i)
        if alarm_msg:
            ev = {"check": "dewpoint_trough", "dt": dt, "level": "alarm", "msg": alarm_msg}
            all_events.append(ev)
            if _printing_enabled():
                print(f"{RED}ALARM   {prefix} {alarm_msg}{RESET}")
            append_anomaly(column="DewPoint_Trough", anomaly_type="temp",
                           anomaly_level="critical", anomaly_reason=alarm_msg,
                           source=str(dp_path))

        # -- DewPoint sample-gap check (replay-mode only) --
        gap_ev = check_dewpoint_gap(dew_rows, i, rs, source=str(dp_path), silent=True)
        if gap_ev:
            all_events.append(gap_ev)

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

            # -- Nitrogen (LN2) stagnation check, slope reversal, abs range --
            if frame_name_replay is not None:
                f_unix_arr, f_val_arr, f_rows = temp_lookup[frame_name_replay]
                f_idx = bisect_right(f_unix_arr, unix_t) - 1
                if f_idx >= 0:
                    frame_val_replay   = f_rows[f_idx][2]
                    frame_source_replay = str(run_dir / f"{frame_name_replay}.txt")
                    dew_slope   = _recent_slope_per_minute_indexed(
                        dew_rows, i, STAGNATION_WINDOW_MINUTES)
                    frame_slope = _recent_slope_per_minute_indexed(
                        f_rows, f_idx, STAGNATION_WINDOW_MINUTES)
                    if dew_slope is not None and frame_slope is not None:
                        stz_ev = check_nitrogen_stagnation(
                            dew_slope, frame_slope, rs, dt,
                            dew_val=dp_val, frame_val=frame_val_replay,
                            dew_source=str(dp_path),
                            frame_source=frame_source_replay,
                            silent=True)
                        if stz_ev:
                            all_events.append(stz_ev)

                    if frame_slope is not None:
                        rev_ev = check_frame_slope_reversal(
                            frame_slope, frame_val_replay, rs, dt,
                            source=frame_source_replay, silent=True,
                            rows=f_rows, end_idx=f_idx)
                        if rev_ev:
                            all_events.append(rev_ev)

                    range_ev = check_frame_absolute_range(
                        frame_val_replay, rs, dt,
                        source=frame_source_replay, silent=True)
                    if range_ev:
                        all_events.append(range_ev)

    # ---- SummaryNoise check ----
    if VERBOSE:
        print(f"\n{YELLOW}--- SummaryNoise mean/median check ---{RESET}")
    sn_events = check_summary_noise_files(run_dir, source_tag=str(run_dir))
    for ev in sn_events:
        all_events.append({**ev, "check": "summary_noise_mean_median",
                           "level": ev["level"]})

    if not all_events:
        append_status_ok(source=str(run_dir))

    # Belt-and-braces final flush (append_anomaly already writes on every
    # call, so this is normally a no-op, but guarantees the file on disk
    # matches the in-memory log even if something above changed it directly).
    flush_anomaly_log()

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
  python anamoly_detector.py [--live] [--debug]
      Start live monitoring (polls every {interval}s).
      --live : print coloured output to terminal and play beep sounds.
               Default (no flag): silent — writes only to anomalies.json.
      --debug: dump the raw data windows behind the DewPoint-minima and
               FrameTemperature-slope-reversal calculations, and each
               check's config, but ONLY at the moment an alarm actually
               fires for that check (not on warnings, not on every pass).
               Works independently of --live.

  python anamoly_detector.py test <run_number> [--live] [--debug]
      Replay a completed run from disk and log all anomalies that would
      have fired. ALARM/WARNING lines are always printed to the terminal
      as they're found (you don't need --live for that) and a summary is
      printed at the end. --live additionally plays beep sounds; --debug
      shows the raw data behind alarm-triggering calculations. This mode
      also runs the DewPoint max-sample-gap check (replay-only).
      The anomaly log (anomalies.json) is written directly into the run's
      own directory, e.g. Run_<n>/anomalies.json.

Examples:
  python anamoly_detector.py                  # silent live monitoring
  python anamoly_detector.py --live           # verbose live monitoring
  python anamoly_detector.py test 227         # replay run 227, prints results
  python anamoly_detector.py test 227 --live  # replay + beeps
  python anamoly_detector.py test 227 --live --debug  # + data dumps
""".format(interval=CHECK_INTERVAL_SECONDS)


def parse_args():
    """
    Parse sys.argv and return (mode, run_number_or_None).
    Also sets the global VERBOSE, DEBUG, and ALWAYS_PRINT_RESULTS flags.
    """
    global VERBOSE, DEBUG, ALWAYS_PRINT_RESULTS

    args = [a for a in sys.argv[1:]]   # mutable copy

    # Extract --debug anywhere in the arg list
    if "--debug" in args:
        DEBUG = True
        args.remove("--debug")
    else:
        DEBUG = False

    # Extract --live anywhere in the arg list
    if "--live" in args:
        VERBOSE = True
        args.remove("--live")
    else:
        VERBOSE = False

    if not args:
        # Plain live monitoring stays silent unless --live was given.
        if not VERBOSE:
            logging.disable(logging.CRITICAL)
        ALWAYS_PRINT_RESULTS = False
        return "live", None

    if len(args) == 2 and args[0] == "test":
        try:
            run_number = int(args[1])
        except ValueError:
            print(f"{RED}Error: run_number must be an integer, got '{args[1]}'{RESET}\n")
            print(USAGE_TEXT)
            sys.exit(1)
        # Replay ("test") runs always print results to the terminal, even
        # without --live - you're actively running a test and want to see
        # what happened, not just have it silently land in a JSON file.
        ALWAYS_PRINT_RESULTS = True
        if not VERBOSE:
            logging.disable(logging.CRITICAL)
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

    # Live mode: anomaly log lives inside Current_Run/ itself.
    set_anomaly_log_target(CURRENT_RUN_DIR / "anomalies.json")

    info(f"Starting burn-in monitor (every {CHECK_INTERVAL_SECONDS}s | "
         f"trough threshold {DEWPOINT_THRESHOLD_C} °C | "
         f"startup ignore {STARTUP_IGNORE_MINUTES} min | "
         f"min depth gate {DEWPOINT_MINIMUM_DEPTH_C} °C | "
         f"slope window {SLOPE_WINDOW_MINUTES} min / smoother {SLOPE_SMOOTH_SECONDS} s | "
         f"temp danger {TEMP_DEWPOINT_DANGER_C} °C | "
         f"temp warning {TEMP_DEWPOINT_WARNING_C} °C | "
         f"frame min margin {FRAME_TEMP_DEWPOINT_MIN_MARGIN_C} °C | "
         f"nitrogen stagnation window {STAGNATION_WINDOW_MINUTES} min / "
         f"tolerance {STAGNATION_SLOPE_TOLERANCE_C_PER_MIN} °C/min | "
         f"frame hold points {FRAME_TEMP_HOLD_POINTS_C} +/- {FRAME_TEMP_HOLD_TOLERANCE_C} °C | "
         f"frame abs range [{FRAME_TEMP_ABS_MIN_C}, {FRAME_TEMP_ABS_MAX_C}] °C | "
         f"noise mean/median threshold {SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD} | "
         f"anomaly log -> {ANOMALY_JSON_PATH} | "
         f"verbose={'yes (--live)' if VERBOSE else 'no (silent)'} | "
         f"debug={'yes' if DEBUG else 'no'}")
    # Non-overlapping, non-lagging cadence: each cycle only starts once the
    # previous one has fully finished (poll_once() below is a plain
    # synchronous call, so this is already guaranteed - there's no thread
    # or async task left running in the background). We time each cycle
    # and only sleep for whatever's left of CHECK_INTERVAL_SECONDS; if the
    # cycle itself took longer than that (e.g. a slow/flaky read), we skip
    # the sleep entirely and start the next cycle immediately instead of
    # waiting a fixed amount and drifting further behind real time.
    while True:
        cycle_start = time.time()
        try:
            poll_once()
        except Exception as e:
            alert(f"Unexpected error while checking: {e}",
                  column="System", source="poll_once")
        elapsed   = time.time() - cycle_start
        remaining = CHECK_INTERVAL_SECONDS - elapsed
        if remaining > 0:
            time.sleep(remaining)
        else:
            info(f"Cycle took {elapsed:.1f}s (>= {CHECK_INTERVAL_SECONDS}s interval) - "
                 f"starting next cycle immediately, no extra wait.")


if __name__ == "__main__":
    main()
