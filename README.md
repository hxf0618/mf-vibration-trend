# mf-vibration-trend

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its
baseline changed: `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, or `insufficient_data`.

## Approach

`main.py` (Python 3.13, standard library only) reads one JSON line
(`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` and writes one JSON
line (`label`, `onset_time`) to `MAKEFUN_OUTPUT_DIR`:

- Log-transform values and split off low inactive (floor) readings with
  a 1-D 2-means split that requires a real gap and a low cluster well
  below the series level, so a step's lower plateau is never mistaken
  for a floor.
- Drop isolated sensor glitches (a point far from both neighbours while
  the neighbours agree), then rolling-median smooth.
- Apply rules A (fewer than 15 active readings) and B (active span under
  14 days) for `insufficient_data`.
- Find the change point with a best two-line (log value vs time) split
  by least squares via prefix sums, then refine the onset by scanning
  near the split for the first readings that clear the local baseline's
  own upper level and stay up for 14 days.
- Separate a spike (clear elevated run that recovers toward baseline)
  from a step (flat new plateau, possibly with a ramp or overshoot) and
  a sustained rise (middle post segment still below the late segment).
- Rule C: a clear departure confined to the last 2–5 readings is
  `insufficient_data`.

Local grade on the kit's 8 public examples: 8/8.
