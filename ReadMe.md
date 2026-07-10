# Burn-in Box Dashboard Monitor

`anamoly_detector.py` watches a burn-in run's dashboard data (temperatures,
dew point, noise summaries) and flags problems — either live, as a run
progresses, or retroactively by replaying a finished run's log files.

Every check cycle writes an outcome to **`anomalies.json`**, right inside
the run directory it just checked: an `"ok"` status if nothing was wrong,
or `warning`/`critical` entries if something was.

## Quick start

```bash
# Watch the current run live, silently (JSON only, no terminal output/beeps)
python anamoly_detector.py

# Same, but print coloured ALARM/WARNING lines and beep when something fires
python anamoly_detector.py --live

# Replay a finished run and see what would have fired
python anamoly_detector.py test 227

# Replay with beeps too
python anamoly_detector.py test 227 --live

# Replay with beeps AND raw-data debug dumps behind each alarm
python anamoly_detector.py test 227 --live --debug
```

## What it checks

| # | Check | Notes |
|---|-------|-------|
| 1 | Run directory reachable | Alarms if `Datetime.txt`/`DewPoint.txt` can't be read for `UNREACHABLE_THRESHOLD_SECONDS` straight. |
| 2 | Plots updating | Alarms if `Datetime.txt`'s timestamp drifts more than `DATETIME_DRIFT_THRESHOLD_SECONDS` from the system clock. |
| 3 | New DewPoint data arriving | Alarms if `DewPoint.txt`'s newest row and `Datetime.txt` disagree by more than `TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS`. |
| 4 | Dew point trough | Finds the most recent local minimum in DewPoint; alarms if it never got colder than `DEWPOINT_THRESHOLD_C`. |
| 5 | Temperature vs. dew point | **All** `*Temperature` sensors (incl. ChillerSet): hard alarm if temp ever reaches/crosses dew point. **FrameTemperature**: alarm if margin < `FRAME_TEMP_DEWPOINT_MIN_MARGIN_C`. **Everything else**: alarm below `TEMP_DEWPOINT_DANGER_C` margin, warning below `TEMP_DEWPOINT_WARNING_C` margin. |
| 6 | SummaryNoise JSON | Warns per-iteration if `abs(mean - median) > SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD` in any `SummaryNoise_*.json`. |
| 7 | Nitrogen (LN2) stagnation | Alarms if both DewPoint and FrameTemperature are flat (slope < `STAGNATION_SLOPE_TOLERANCE_C_PER_MIN`) over the trailing `STAGNATION_WINDOW_MINUTES`. Skipped while FrameTemperature is sitting at a hold point. |
| 8 | FrameTemperature slope reversal | Alarms if FrameTemperature's ramp direction flips mid-ramp, away from an expected hold point. |
| 9 | FrameTemperature absolute range | Alarms if FrameTemperature ever leaves `[FRAME_TEMP_ABS_MIN_C, FRAME_TEMP_ABS_MAX_C]`. |
| 10 | DewPoint sample gaps | **Replay only.** Alarms if consecutive DewPoint rows are more than `DEWPOINT_MAX_GAP_SECONDS` apart. Live mode already covers this via check #1. |

## Modes

- **Default (silent live)** — `python anamoly_detector.py`. Polls forever,
  writes only to `anomalies.json`, no terminal output, no beeps.
- **`--live`** — adds coloured `ALARM`/`WARNING` terminal lines and beep
  sounds.
- **`--debug`** — dumps the raw data window behind a DewPoint-trough or
  FrameTemperature-slope-reversal calculation, but only the moment that
  check actually alarms (not every pass, not for warnings). Each check's
  config block prints once per run. Works with or without `--live`.
- **`test <run_number>`** — replays a finished run (`Run_<run_number>/`)
  from disk instead of polling live. Unlike live mode, replay **always**
  prints `ALARM`/`WARNING` lines and a final summary to the terminal, so
  you can see results without needing `--live`. Add `--live` on top just
  to get beeps, or `--debug` for the raw-data dumps.

## Where the output goes

`anomalies.json` is written **inside the run directory being checked**,
not the current working directory:

- Live mode → `Current_Run/anomalies.json`
- `test <run_number>` → `Run_<run_number>/anomalies.json`

Every check cycle appends one of two things:

- If nothing was wrong: a single `"Status"` / `"ok"` record.
- If something fired: the normal `warning`/`critical` records for
  whatever tripped.

Record shape:

```json
{
  "column": "FrameTemperature",
  "anomaly_type": "temp",
  "anomaly_level": "critical",
  "anomaly_reason": "FrameTemperature: -30.10 °C is only 3.20 °C above dew point -33.30 °C ...",
  "timestamp": "2026-07-10 06:15:51",
  "source": "/home/vsinha/remote_server/Current_Run/FrameTemperature.txt"
}
```

## Live-mode cadence

Each poll cycle only starts once the previous one has fully finished.
The loop waits out whatever's left of `CHECK_INTERVAL_SECONDS` (60s) after
a cycle completes; if a cycle itself takes longer than that, the next one
starts immediately instead of tacking a fixed extra delay on top — so the
monitor doesn't drift further and further behind real time.

## Key configuration (top of the file)

| Constant | Default | Meaning |
|---|---|---|
| `RUNS_BASE_DIR` | `/home/vsinha/remote_server/` | Where `Current_Run/` and `Run_<n>/` live. |
| `CHECK_INTERVAL_SECONDS` | `60` | Live poll cadence. |
| `UNREACHABLE_THRESHOLD_SECONDS` | `300` | How long the run dir can be unreadable before alarming. |
| `DATETIME_DRIFT_THRESHOLD_SECONDS` | `240` | Max allowed clock drift for `Datetime.txt`. |
| `TIMESTAMP_CONSISTENCY_TOLERANCE_SECONDS` | `240` | Max allowed gap between `DewPoint.txt` and `Datetime.txt` timestamps. |
| `DEWPOINT_THRESHOLD_C` | `-35` | Dew point trough must reach at least this cold. |
| `SLOPE_WINDOW_MINUTES` / `SLOPE_SMOOTH_SECONDS` | `20` / `200` | Trough-finder slope window and smoothing. |
| `STARTUP_IGNORE_MINUTES` / `DEWPOINT_MINIMUM_DEPTH_C` | `0` / `0` | Gate early/shallow troughs out of the check. |
| `TEMP_DEWPOINT_DANGER_C` / `TEMP_DEWPOINT_WARNING_C` | `5` / `8` | Margin bands for ordinary temperature sensors. |
| `FRAME_TEMP_DEWPOINT_MIN_MARGIN_C` | `4.99` | Hard minimum margin for FrameTemperature. |
| `STAGNATION_WINDOW_MINUTES` / `STAGNATION_SLOPE_TOLERANCE_C_PER_MIN` | `5` / `0.02` | LN2-stagnation flatness window/tolerance. |
| `FRAME_TEMP_HOLD_POINTS_C` / `FRAME_TEMP_HOLD_TOLERANCE_C` | `[-35, 20]` / `2` | Expected FrameTemperature dwell points. |
| `FRAME_TEMP_ABS_MIN_C` / `FRAME_TEMP_ABS_MAX_C` | `-36` / `30` | Absolute allowed FrameTemperature range. |
| `DEWPOINT_MAX_GAP_SECONDS` | `60` | Max allowed gap between DewPoint samples (replay only). |
| `SUMMARY_NOISE_MEDIAN_MODE_THRESHOLD` | `0.01` | Max allowed `abs(mean - median)` per SummaryNoise iteration. |

## File layout expected

```
RUNS_BASE_DIR/
├── Current_Run/                  # live mode reads/writes here
│   ├── Datetime.txt
│   ├── DewPoint.txt
│   ├── *Temperature.txt          # discovered via glob
│   ├── SummaryNoise_*.json
│   └── anomalies.json            # written by this script
└── Run_<n>/                      # replayed by `test <n>`
    ├── DewPoint.txt
    ├── *Temperature.txt
    ├── SummaryNoise_*.json
    └── anomalies.json            # written by this script
```

Temperature/DewPoint `.txt` files support two formats: the current
3-column `unixtime "YYYY-MM-DD HH:MM:SS" value`, and an older 2-column
`unixtime,value` CSV fallback (datetime derived from the unix timestamp).
