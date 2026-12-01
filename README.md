# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/aminmaghfuriprive/vibration-trend-privem/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/aminmaghfuriprive/vibration-trend-privem/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) ($20).

`main.py` (Python 3.13 stdlib only) reads one JSON line per `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"label", "onset_time"}`
to the matching `.out` in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Method: drop low inactive-floor readings (largest log-value gap), drop
isolated glitches, apply the insufficient-data rules (A: <15 active readings,
B: active span <14 days, C: 2–5 elevated tail readings), then classify the
active series from a time-binned profile plus step-vs-rise model fits and a
rolling-median spike test. Onset is the midpoint of the readings bracketing
the departure (threshold crossing for steps/spikes, local hinge fit for
rises). Deterministic: no randomness, clock, or network.

Dev examples: 8/8 pass with the kit's reference checker; synthetic stress
tests (rises, steps, spikes, no-change with cycles/gaps/transients/glitches,
rules A/B/C): 23/24.
