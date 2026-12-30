# Snowfield: offline evidence benchmark

The original Python camera pipeline remains frozen on this review branch. This separate offline entry point measures detector behavior in recorded files instead of assuming a live webcam is a benchmark. New code is a conservative engineered candidate, not a learned snow classifier or certified weather instrument.

## Reproduce

Use Python 3.11+ and compatible OpenCV/NumPy (`requirements-lab.txt`). The package was tested with the Debian OpenCV 4.10.0 Python binding and NumPy 2.2.4, and is also intended to run with the wheel dependency set. Node 18+ is needed only for replay JavaScript tests.

```sh
python3 -m pip install -r requirements-lab.txt
python3 -m snowlab.fixtures /tmp/snow-fixtures
python3 -m snowlab.run /tmp/snow-fixtures/manifest.json /tmp/snow-fixtures/report.json
python3 -m snowlab.build_replay /tmp/snow-fixtures/report.json /tmp/snow-fixtures/replay.html
python3 -m unittest discover -s tests -v
node --test snowlab/replay.test.cjs
```

The synthetic clips deliberately cover clear background, small bright moving flakes, headlights, exposure jumps and long thin streaks. They are never combined with real weather accuracy metrics. The browser replay is offline; attach media locally and it verifies full-file SHA-256 before playback. The evidence slider works without video. No generated media or private data belongs in Git.

## Recorded footage manifest

Provide JSON with `schema_version: 1` and `clips`, each containing `id`, `storm_id`, `split` (`development`, `evaluation`, or `synthetic`), relative `path`, SHA-256 `sha256`, `kind` (`real` or `synthetic`), and `condition` (`clear`, `rain`, `snow`, `light_snow`, `heavy_snow`, `unknown`). Generic `snow` means observed falling particles, not quantitative severity. For real clips include `source_url`, `license`, `label_basis`, and preferably `author`, `license_url`, `download_url`. Evaluation requires a labeled real clip in a storm group not used in development. Identical hashes and storm groups crossing splits are refused. The loader allows an optional predeclared `evaluation_interval_s: [start,end]`, and `timestamp_policy`: default `media_pts`, or `explicit_cfr` only if source frame rate is known/verified. File paths resolve relative to the manifest. Real deployment needs substantially more independent sites/events and independently reviewed labels before generalization claims.

The runner verifies original detector Git blob hashes. Both engines receive the same frames resized (never upsampled) to the frozen maximum long edge; decoded frames are hashed before resizing. Source media times are independent of runtime speed; original crossing cooldown uses media time for offline replay. Binary snow-presence uses the predeclared pixel-proxy threshold and abstains if fewer than half of post-warmup frames are valid. Counts and per-split coverage, including unscored labels, are reported. The protocol JSON records the exact limitations. This is not a frame-weighted statistical test: a clip is the unit of scoring.

## Candidate detector controls

- `snow_roi: [x0,y0,x1,y1]` normalized fixed region, default upper/central scene. Strongly recommend choosing ROI prior to evaluation. Optical-flow corner alignment, exposure-transient abstention, local bright motion morphology, large saturated-light suppression and long-thin streak filtering are heuristics. Lack of texture abstains unless `fixed_camera:true` is declared; still reported as unverified shift. Rain/snow ambiguity remains.
- `road_roi` and `line_y_fraction` customize the road region and crossing line. Motion blobs are **tracked candidates**, not classified vehicles. A persistent ID survives nearby observations for a short time; hysteresis requires a genuine observed side transition. Camera/exposure instability clears tracks and rewarms background. Occlusions, dense traffic and look-alikes still need real annotated validation.
- `visibility_calibration` is optional; requires `fixed_camera:true`, matching `camera_id`, method `surveyed_landmark_contrast`, nonempty `reference_id`, and at least two sorted distinct surveyed distance landmarks (`distance_m`, `clear_contrast`, normalized `target` and `background` ROIs). Threshold `contrast_ratio_threshold` defaults to 0.35. An interval is formed from farthest visible and nearest invisible references; inconsistent visibility, exposure or reference-frame alignment abstains. This is a contrast-based landmark interval, **not meteorological optical range**. No real calibration is invented if absent.
- Optional `truth.crossings` list contains `{time_s,direction}` events; output includes count error, best ordered one-to-one time matching under frozen tolerance, and direction-sensitive matching only when annotated. Optional `truth.visibility_m` list contains `{time_s,distance_m}` references; interval containment and distance beyond interval are reported, only for nearby recorded rows. No truth means no such scores, not zero error.

The historical unsourced weather-context placeholder is no longer included; no weather-fusion helper is used by the active detector or replay. No station observations or physical snowfall-rate labels have been fabricated. If independently sourced station context is available, add `recording_start_utc`, `recording_start_source`, and `weather_observations` entries (`station`, offset-bearing `time_utc`, `summary`, `source_url`) to the predeclared manifest; build with `--manifest path/to/manifest.json`. The nearest observation within ±5 minutes is shown as context, never co-located truth. No automatic road-safety decisions should be made from this system.

The separate `--engine guarded` option is a retrospective boundary-clipping experiment rejected by the real vehicle fixture checks; it is not the default. See [benchmark report](../benchmarks/README.md).
