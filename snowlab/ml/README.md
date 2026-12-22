# Can moving pixels distinguish falling snow from rain and traffic?

A small **trained** temporal classifier and a deliberately conservative camera-motion gate. This is an exploratory offline ML pilot, not a production weather service. It estimates visible falling snow, not snow accumulation, snowfall rate, optical visibility, road safety, or a calibrated probability.

## Actual experiment (2026-12-22)

Five CC0/CC BY footage clips from four creator groups supplied the training data (3 snow, 2 non-snow). Two further creator groups were assigned to evaluation before any numeric feature extraction or fitting (1 snow, 1 rain). The previous project's eight benchmark videos were not reused. Labels were assigned from source provenance and sampled decoded frame inspection, not meteorological instruments. Uncertain labels and duplicate-derived footage were excluded. No raw videos are included in this package.

The training algorithm is group- and class-weighted L2 logistic regression, using four predetermined features of small compact/elongated bright moving components, bright activity and overall motion. It standardizes with training-only statistics and learns four numerical coefficients plus intercept. No pretrained model or external service is required. Temporal evidence must pass a camera translation/illumination gate (at least 50% valid sampled pairs, at least four pairs), and scores within (0.4, 0.6) are withheld rather than classified. Neither the thresholds nor feature definitions were tuned using evaluation scores.

| Held-out video | Ground truth | Original v1 | Learned pilot |
|---|---|---|---|
| Hockenheim residential street | Snow | Snow (4.8392% proxy) | Snow (score .6353, 65/65 valid pairs) |
| Japanese temple rain chain | No snow | Snow (7.6588% proxy; false positive) | Abstain (4/54 valid pairs: failed motion/illumination gate) |

The original detector classified both clips, giving 50% balanced accuracy. The trained model classified only one clip (50% coverage); its balanced accuracy **counting abstentions as errors is also 50%**. Balanced accuracy on classified examples alone is undefined because it classified no negative. This is not an improvement in accuracy and not evidence of deployable reliability. The only positive signal is appropriate withholding of a highly moving clip rather than issuing an incorrect snow detection. The rain-chain scene is not a roadway; there is no independent road-camera negative in this holdout. The training set contains 2,683 decoded frames but only **five labeled training clips** (four groups); do not mistake frames for independent examples. In-sample coverage was only 2/5. All 697 held-out video frames were decoded for baseline comparison.

The baseline is the original spotlight detector with exact Git blob SHA-1 `d4a2197d6d37f1ef215339cf6737c64d19096735`, mean proxy threshold .025%, 1-second warm-up, max processing edge 640 and actual media presentation timestamps. The learned features sample at 5 Hz, longest edge 320. All input media bytes are pinned by SHA256, and FFmpeg -xerror independently decoded every used clip without a decode error. Some nominal container frame-count estimates differ from actual decoded frame counts; actual counts are reported.

## Audit and rerun

Files:
- `manifest.json`: source and download URLs, dates, attribution, media hashes, exclusion reasons and fixed creator-disjoint split.
- `protocol.json`, `freeze.sha256`: fixed methodology and code/manifest hashes recorded before first numerical run.
- `weights.json`: learned parameters written before evaluation features were extracted.
- `result.json`: exact per-source features, scores, decisions, coverage and baseline comparison.
- `model.py`, `pilot.py`, `infer.py`, `test_ml.py`: runnable implementation and focused synthetic implementation tests (not model validation).

Run from repository root with Python 3, OpenCV 4.10.0 and NumPy 2.2.4 (later compatible versions may differ numerically). Obtain media into a local, ignored directory using the download URLs in the manifest. Check source terms and exact SHA256; files with changed bytes must not be substituted without a new manifest. The audit references public CC0/CC BY licenses, not an independent legal opinion. Do not commit or redistribute video bytes or identifying camera imagery.

```bash
sha256sum -c snowlab/ml/freeze.sha256
python -m unittest snowlab.ml.test_ml -v
python -m snowlab.ml.pilot snowlab/ml/manifest.json /path/to/local/media . /tmp/snow-ml-replay
python -m snowlab.ml.infer /path/to/local/clip.webm
```

The inference command returns a model score (not probability), evidence coverage and snow/no-snow/abstain. It does not issue an action or road advisory. The pilot does not access any network service.

## Next evidence gate

Gather many independent known-condition municipal camera clips under documented licenses: fixed camera scenes, rain/clear traffic, night headlights, blowing versus falling snow, and snow-covered roads without active snowfall. Group by camera, creator, site and event; reserve multiple independent cameras/events per class. Have separate reviewers label visible conditions before numerical extraction, report disagreements and exclusions, compare against simple baselines and report classwise false positives, misses, coverage, uncertainty intervals and empirical calibration. No operational or sales-readiness claim is justified until external validation demonstrates useful safe coverage with substantially lower false alarms and clear geographic/weather limits.
