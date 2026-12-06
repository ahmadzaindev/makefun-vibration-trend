# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty. `main.py` (Python 3.13, standard library only) reads a JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

## Approach

The series is analysed in log-amplitude space, where baseline changes are
additive and noise is roughly symmetric.

1. **Active readings.** A low inactive floor cluster (a wide empty gap in
   log space, far below the operating readings, interleaved with them or a
   short prefix) is excluded. Rules A and B then apply directly: fewer
   than 15 active readings, or an active span under 14 days, is
   `insufficient_data`.
2. **Glitches.** Isolated readings far outside the range of a wide
   neighbourhood are dropped from the shape analysis (their timestamps
   still count for rules A/B/C).
3. **Operating levels.** Recurring level offsets are estimated with
   2-medians clustering — globally when the trend range is small, on
   residuals from an upper-level-tracking smooth trend otherwise — and
   removed, so mix shifts between operating levels cannot mimic a step.
   A level must recur substantially in both halves of the span.
4. **Departure and shape.** A two-mean changepoint search (L2 on
   winsorized values) locates the departure; magnitude and significance
   gates (log-space floor plus a MAD-based noise threshold) decide
   whether it is real. The post-onset shape is classified from the
   sustained peak, the end level, and robust slopes: recovery to near
   baseline gives `spike_recovery`, a still-rising end gives
   `sustained_rise`, otherwise `step_stable`.
5. **Onset.** Steps and spikes use a walk-back crossing of a time-median
   (or time-quantile) smoothed series at 42%/35% of the departure, which
   matches both abrupt transitions and ramps centred on the onset. Rise
   onsets come from a two-slope broken-stick fit, or — when the baseline
   carries a strong cycle — from a sinusoid fitted to the pre-rise
   segment and extrapolated until the series departs above it for good.
6. **Rule C.** If no confirmed change is found, a clear departure
   confined to the very end (2–5 elevated readings, midpoint span under
   7 days, not a decaying restart transient and not a return to an
   earlier high regime) is `insufficient_data`; anything else is
   `no_change`.

Local grade on the public dev pack: 8/8 cases, score 100.
