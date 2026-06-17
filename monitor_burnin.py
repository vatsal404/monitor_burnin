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
        TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS. This catches a dead/stuck
        acquisition process even while the dashboard itself looks alive.

  4. Is data being taken consistently (no gaps in acquisition)?
     -> looks at the spacing between consecutive DewPoint timestamps and
        alarms if the most recent gap is much bigger than the normal
        ~7-8s spacing.

  5. Did the dew point ever turn around before getting cold enough?
     -> walks the DewPoint series, finds the most recent point where the
        trend flips from falling to rising (a local minimum / trough), and
        alarms if that trough's value is above DEWPOINT_THRESHOLD_C.

Alerts print loudly to the terminal AND try to make the machine running
this script beep. To add email later, fill in send_email() and call it
from alert().
"""

import re
import time
import platform
import logging
import subprocess
from datetime import datetime

import requests
import numpy as np
# ---------------------------------------------------------------------------
# CONFIG - fill these two in
# ---------------------------------------------------------------------------
# Right-click the "txt" button under each panel -> "Copy link address",
# then paste the result here.
DATETIME_TXT_URL = "http://10.4.11.79/Current_Run/Datetime.txt"
DEWPOINT_TXT_URL = "http://10.4.11.79/Current_Run/DewPoint.txt"

CHECK_INTERVAL_SECONDS = 60                    # how often this script polls the dashboard
UNREACHABLE_THRESHOLD_SECONDS = 5 * 60         # alarm if dashboard unreachable this long
DATETIME_DRIFT_THRESHOLD_SECONDS = 4 * 60      # alarm if Datetime.txt's time is off from now by this much
TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS = 4 * 60   # alarm if DewPoint.txt's newest row and
                                                # Datetime.txt disagree by more than this
GAP_MULTIPLIER = 5                             # alarm if a DewPoint gap is > this x the normal spacing
DEWPOINT_THRESHOLD_C = -36                   # alarm if a trough (local minimum) is above this

REQUEST_TIMEOUT = 10     # seconds, per HTTP request
ALARM_BEEP_COUNT = 10     # how many beeps to attempt per alarm

# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------
RED, GREEN, YELLOW, RESET = "\033[91m", "\033[92m", "\033[93m", "\033[0m"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("burnin_monitor")


def beep(times: int = ALARM_BEEP_COUNT):
    """Best-effort attempt to make the machine running this script make an
    audible sound. Never raises - a sound failure should never take down
    the monitor. Note: this beeps on whatever computer is *running* the
    script, not necessarily the one you're looking at (e.g. if you SSH
    into a lab machine to run this, the sound plays there)."""
    system = platform.system()
    try:
        if system == "Darwin":  # macOS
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
                    subprocess.run(cmd, check=True, timeout=5,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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


def alert(message: str):
    """Raise an alarm: log it loudly and try to beep."""
    log.warning(f"{RED}*** ALARM: {message} ***{RESET}")
    beep()
    # TODO: send_email(subject="Burn-in monitor alarm", body=message)


def ok(message: str):
    log.info(f"{GREEN}{message}{RESET}")


def info(message: str):
    log.info(message)


# ---------------------------------------------------------------------------
# fetch / parse
# ---------------------------------------------------------------------------
def fetch_text(url: str) -> str:
    resp = requests.get(url, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.text


def parse_datetime_txt(text: str) -> datetime:
    """'Updated plots for Run 227 at 2026-06-17 05:28:12' -> datetime"""
    m = re.search(r"at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text)
    if not m:
        raise ValueError(f"Could not find a timestamp in Datetime.txt: {text!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")


# Matches "UnixTime  DateTime  DewPoint" rows regardless of whether the
# file uses tabs/spaces/newlines between fields.
ROW_RE = re.compile(r"(\d+)\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+(-?\d+(?:\.\d+)?)")


def parse_dewpoint_txt(text: str):
    """Returns [(unixtime, datetime, dewpoint_C), ...] sorted oldest->newest."""
    rows = []
    for m in ROW_RE.finditer(text):
        rows.append((
            int(m.group(1)),
            datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S"),
            float(m.group(3)),
        ))
    rows.sort(key=lambda r: r[0])
    return rows


def find_last_local_minimum(rows):
    """
    Walks (unixtime, datetime, value) rows in chronological order and
    returns the row at the most recent point where the trend flips from
    falling to rising (a trough). Flat runs (equal consecutive values) are
    ignored when judging direction, so a falling -> flat -> rising
    sequence still counts. Returns None if there aren't enough points, or
    no fall-to-rise turn has happened yet.
    """
    if len(rows) < 3:
        return None

    last_minimum = None
    prev_sign = 0
    for i in range(1, len(rows)):
        diff = rows[i][2] - rows[i - 1][2]
        if diff == 0:
            continue  # flat - direction is still whatever it was before
        sign = 1 if diff > 0 else -1
        if prev_sign == -1 and sign == 1:
            last_minimum = rows[i - 1]
        prev_sign = sign
    return last_minimum


# ---------------------------------------------------------------------------
# state carried between polls
# ---------------------------------------------------------------------------
state = {
    "unreachable_since": None,
    "unreachable_alarm_raised": False,
    "datetime_drift_alarm": False,
    "timestamp_mismatch_alarm": False,
    "gap_alarm": False,
    "last_min_alarm_unixtime": None,

    # Persistent trough estimate
    "trough_dewpoint": float("inf"),
    "trough_time": None,
}

def handle_unreachable(err: Exception):
    now = datetime.now()
    if state["unreachable_since"] is None:
        state["unreachable_since"] = now
        info(f"Dashboard unreachable ({err}). Starting "
             f"{UNREACHABLE_THRESHOLD_SECONDS}s grace period before alarming.")
        return
    downtime = (now - state["unreachable_since"]).total_seconds()
    if downtime >= UNREACHABLE_THRESHOLD_SECONDS:
        if not state["unreachable_alarm_raised"]:
            alert(f"Dashboard has been unreachable for {downtime:.0f}s: {err}")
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
            alert(f"Datetime.txt time ({last_update}) differs from the system "
                  f"clock by {drift:.0f}s (> {DATETIME_DRIFT_THRESHOLD_SECONDS}s).")
        state["datetime_drift_alarm"] = True
    else:
        if state["datetime_drift_alarm"]:
            ok(f"Datetime.txt is back in sync with the system clock ({drift:.0f}s).")
        state["datetime_drift_alarm"] = False
        info(f"Datetime.txt time {last_update} is {drift:.0f}s from system clock - OK")


def check_timestamp_consistency(last_update: datetime, newest_dewpoint_row):
    _, dew_dt, _ = newest_dewpoint_row
    diff = abs((last_update - dew_dt).total_seconds())
    if diff > TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS:
        if not state["timestamp_mismatch_alarm"]:
            alert(f"DewPoint.txt's newest timestamp ({dew_dt}) and Datetime.txt's "
                  f"timestamp ({last_update}) disagree by {diff:.0f}s "
                  f"(> {TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS}s) - acquisition "
                  f"may have stalled even though the dashboard is up.")
        state["timestamp_mismatch_alarm"] = True
    else:
        if state["timestamp_mismatch_alarm"]:
            ok("DewPoint.txt and Datetime.txt timestamps are back in sync.")
        state["timestamp_mismatch_alarm"] = False
        info(f"DewPoint.txt and Datetime.txt timestamps agree within "
             f"{TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS}s - OK")


def check_sampling_gap(rows):
    if len(rows) < 2:
        return
    gap = rows[-1][0] - rows[-2][0]
    deltas = sorted(rows[i + 1][0] - rows[i][0] for i in range(len(rows) - 1))
    median_gap = deltas[len(deltas) // 2] if deltas else gap
    if median_gap > 0 and gap > GAP_MULTIPLIER * median_gap:
        if not state["gap_alarm"]:
            alert(f"Irregular DewPoint sampling: last gap was {gap}s, "
                  f"expected ~{median_gap}s.")
        state["gap_alarm"] = True
    else:
        if state["gap_alarm"]:
            ok("DewPoint sampling gap closed back up.")
        state["gap_alarm"] = False


def check_dewpoint_minimum(rows):

    # Need at least 11 points to calculate slope
    if len(rows) < 11:
        info("Not enough DewPoint points to estimate trough yet.")
        return

    #current_val = rows[-1][2]
    #past_val = rows[-11][2]
    y = np.array([r[2] for r in rows[-11:]])
    x = np.arange(len(y))

    slope = np.polyfit(x, y, 1)[0]
    #slope = current_val - past_val

    trough = state["trough_dewpoint"]
    trough_time = state["trough_time"]

    if slope < 0:
        # Still trending downward

        recent_window = rows[-11:]
        candidate = min(recent_window, key=lambda r: r[2])

        cand_unixtime, cand_dt, cand_val = candidate

        if cand_val < trough:
            state["trough_dewpoint"] = cand_val
            state["trough_time"] = cand_dt

            trough = cand_val
            trough_time = cand_dt

            info(
                f"Updated trough estimate: "
                f"{trough:.2f} C at {trough_time}"
            )
        else:
            info(
                f"Cooling trend continues. "
                f"Keeping trough estimate at {trough:.2f} C."
            )

    else:
        # Flat or warming: freeze trough
        info(
            f"Slope non-negative ({slope:.2f}). "
            f"Holding trough estimate at "
            f"{trough:.2f} C."
        )

    # Alarm logic
    if (
        trough_time is not None
        and trough > DEWPOINT_THRESHOLD_C
    ):
        if state["last_min_alarm_unixtime"] != trough_time.timestamp():

            alert(
                f"Estimated trough DewPoint is "
                f"{trough:.2f} C, above threshold "
                f"{DEWPOINT_THRESHOLD_C} C."
            )

            state["last_min_alarm_unixtime"] = trough_time.timestamp()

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

    rows = parse_dewpoint_txt(dewpoint_text)
    if not rows:
        alert("DewPoint.txt returned no parsable rows.")
        return

    check_timestamp_consistency(last_update, rows[-1])
    check_sampling_gap(rows)
    check_dewpoint_minimum(rows)


def main():
    info(f"Starting burn-in monitor (every {CHECK_INTERVAL_SECONDS}s, "
         f"dew point trough threshold {DEWPOINT_THRESHOLD_C} C)")
    while True:
        try:
            poll_once()
        except Exception as e:
            alert(f"Unexpected error while checking: {e}")
        time.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
