# Snow Detection Heatmap

**New pilot: [Snowfield Operations](product/README.md)** — an offline camera-evidence review desk for snow-removal contractors and property managers. Import recorded reports, inspect gaps, verify source video bytes, add timestamped review notes, and export an incident packet. The motion signal is not a validated snow classifier; the pilot needs independent validation and customer testing before operational use.

**Research review — Snowfield:** [offline benchmark and evidence replay](snowlab/README.md) · [recorded diagnostic results](benchmarks/README.md). The frozen candidate did not improve snow classification on the three labeled evaluation clips; vehicle tracking improved some event matches but remains unvalidated as a vehicle classifier. The live webcam detector remains unchanged.

**New: [Snow Observatory](observations/README.md)** is an offline review of the saved log, not a live weather forecast. It charts actual timestamps and exposes missing intervals and readings outside the current detector’s expected range.

[![Timeline graphic showing the archived log's coverage and largest gap](observations/coverage.svg)](observations/README.md)

## Original camera prototype

Snow Detection Heatmap is a computer vision pipeline that analyzes street/traffic video to quantify winter storm conditions over time during our blizzard. It processes each frame to estimate snowfall intensity and visibility, tracks motion/traffic activity, and aggregates signals into a time-based “heatmap” showing when conditions worsen or improve. Its webcam entry point draws an experimental HUD. The included log does not verify weather conditions or support decisions about road safety.

Tech stack: Python, OpenCV (video I/O + frame processing + overlays), NumPy (array math/metrics), Matplotlib (heatmap/plots), Pandas (time aggregation/logs), FFmpeg via OpenCV codec support (MP4 export).
