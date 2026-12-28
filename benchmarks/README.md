# Frozen small diagnostic

**This experiment did not improve snow classification.** The files here are source manifests, attribution and compact numeric aggregates only; no third-party footage, raw frames, large per-frame reports, or unpublished camera data are distributed.

## Protocol and environment

Original detector source blobs are pinned in `snowlab/run.py`. The final prospectively amended protocol is `snowlab/protocol.json` (SHA-256 `75954f2bf4dd1a52a1c9cd903a6c25a2677edbbb8e0a38a4d39afca06ae830b6`), frozen before reading any of the benchmark recordings through either algorithm. Both engines use the same source-media timestamp, no upscaling and longest edge ≤640px, and 0.025% mean snow-candidate pixel threshold. Post-warmup frames require ≥50% valid coverage. Each independent storm group contains one clip here; there are no independently collected quantitative accumulation labels. Labels are from the listed public source and single-reviewer contact-sheet checks, not independent meteorological ground truth.

Runtime: Debian OpenCV 4.10.0 and Python 3.13.5/NumPy 2.2.4 (locally extracted official Debian binding, no system install); the portable wheel dependency set may differ and was not exercised. All 4,498 original weather frames matched exactly in decoded BGR SHA-256 and source PTS between both runs. The public report excludes one development clip (London), whose source license was awaiting review, from distributed clip metrics and reproduction manifest. This leaves 3,856 frames in 7 public-manifest clips, including 2 with unknown snow labels. Original full local run used a manifest with SHA-256 `ba7db08fdc5d8504964232be55a419c8f71fd85369616f2d3856269d4db02194`. The `public_reproduction_manifest_sha256` in the compact report identifies the screened subset; the local original run digest remains separate.

## Snow presence on three evaluation clips

| Clip (reference) | Baseline mean proxy % | Candidate mean proxy % | Outcome |
|---|---:|---:|---|
| NYC Verdi Square (falling snow) | 1.19214 | 0.19706 | both correct |
| Rainwater waves (rain) | 0.52094 | 0.12696 | both false positive |
| Cologne nighttime headlights (non-snow) | 0.95171 | 0.28427 | both false positive |

Both engines classified **1/3 correctly**, full clip coverage. Candidate reduces numerical proxy response to negative scenes but fails the frozen discrimination threshold. Lower proxy magnitude is not itself a win. On the two publicly reportable labeled development clips, baseline 0/2; candidate abstains on Himachal snowfall (no verified stable corners) and misclassifies Kerala rain. Unknown Pangi/Dallas clips are retained as stress cases only. No threshold retuning on evaluation footage was performed. This is a tiny selected clip diagnostic, not a generalizable estimator.

## Vehicle-only exploratory fixtures (not pooled into snowfall evaluation)

Intel's archived sample videos were separately annotated by one reviewer before their corresponding runs. Crossing truth is approximate time/direction of motor-vehicle bounding-box center passing the normalized line, not physical trajectory. ±0.75 s one-to-one event matching:

| Fixture / true count | Engine | Predicted count | Time matched | Direction matched (frozen ordered) |
|---|---|---:|---:|---:|
| Overhead car-only / 4 | baseline | 3 | 1 | 0 (no direction) |
| | candidate | 5 | 3 | 2 |
| | guarded retrospective | 1 | 0 | 0 |
| Mixed overhead / 2 | baseline | 3 | 1 | 0 (no direction) |
| | candidate | 2 | 1 | 1 |
| | guarded retrospective | 1 | 0 | 0 |

Candidate v1 improves time matching on the first fixture but has identical absolute count error to baseline. It produces an erroneous direction reversal from a very large, edge-clipped foreground blob during the same track. A generic guard rejecting boundary-clipped centroids was implemented after inspection and frozen before the second same-source fixture; synthetic controls prove it refuses that clipped geometric reversal. It **worsens real matching** on both fixtures, so remains a separate rejected experimental option, not the default. Candidate correctly predicted total count on mixed footage but counted a pedestrian as a vehicle-like motion candidate and missed a true annotated car: total-count agreement is not accuracy. Object classification, background-blob association and calibration remain unresolved.

The separately labeled direction-stratified scoring sensitivity removes a global chronological ordering artifact between near-simultaneous opposite-direction crossings. It gives original candidate 3/4 matched directions on car-only rather than frozen globally ordered 2/4. It changes no detections and retains both metrics; mixed result remains 1/2. All timing, one-to-one matches and unmatched events appear in compact JSON.

No surveyed camera landmark/clear reference calibration is available on these clips, so **all real visibility intervals are withheld**. There is no station-aligned external weather observation or physical snowfall-rate truth. The replay displays measured frame-level evidence and explicit unknown statuses when a local source file matches its hash; no claim of road-safety forecasting.

## Recreate locally

Download each listed source only under its stated license. These commands refuse mismatching bytes and do not include or fetch the provisional-license London clip.

```sh
python3 -m snowlab.fetch_media benchmarks/weather-manifest.json
python3 -m snowlab.run benchmarks/weather-manifest.json benchmarks/weather-baseline-report.json --engine baseline
python3 -m snowlab.run benchmarks/weather-manifest.json benchmarks/weather-candidate-report.json --engine candidate
python3 -m snowlab.compare benchmarks/weather-baseline-report.json benchmarks/weather-candidate-report.json /tmp/weather-aggregate.json
python3 -m snowlab.build_replay benchmarks/weather-candidate-report.json benchmarks/weather-replay.html
# repeat explicit media acquisition and run for vehicle-manifest.json and mixed-vehicle-manifest.json
```

Acquisition URLs, source pages, authors, licenses, exact media hash and manual label basis are listed with each manifest. Runtime is local only; no automatic network calls in benchmark or dashboard. No claims of a novel research breakthrough.
