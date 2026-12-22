# External validation: the current snowfall classifier failed

**Status: do not promote or deploy either learned model.** This study specifically tests whether adding new training examples to the original temporal feature classifier helps it distinguish visible falling snow from rain, traffic lights, camera movement, and old snow on the roadside.

## What was actually tested

The original pilot was frozen before this study. Its previous seven labeled clips (including its former two holdouts) are **development only** here. We added two development examples from source-reviewed public footage. We did not reuse the preceding eight-clip historical benchmark. The resulting 9 development clips represented three snow creator/event groups and four negative groups. Two development clips failed the motion eligibility gate; the refit used seven usable clips and three groups per class. We acquired **10 fresh labeled evaluation clips**, spanning three snow groups and five negative groups (one creator contributes to both classes; never split that creator). They were not used in fitting or threshold choice. The camera/storm convenience sample is too small for product qualification.

- 5,269 decoded development frames; 9,939 evaluation frames. These are **19 labels, not 15,208 independent examples**.
- Frozen model, data catalog, split, decision thresholds, and protocol before first numeric feature extraction.
- All 19 active media files were fully decoded with FFmpeg `-xerror`; OpenCV PTS checked strictly increasing. One pre-fit encoding correction preserved the same original 6–16s video segment and restored strict timestamps without changing labels/splits/interval/model. Original and corrected hash recorded in `freeze.json`.
- Training used the same unmodified four features, group/class weighting, and L2 regularization as the original pilot. No hyperparameter tuning. We saved learned weights before evaluating any numerical features.
- Rights: source pages document CC0/CC BY or official-duty NOAA US public domain. License/author/source/bytes recorded for all audited footage; unclear cases, ambiguous snowfall, edited overlays, images and mechanically lofted powder were excluded. No visual copyright/license review is a legal clearance for all commercial uses. No raw footage or snapshots are included. NPS rights-unconfirmed material was not used.
- Two edited source files were cut to visually continuous sections **before scoring** using deterministic, lossless FFV1 without changing playback speed. NOAA source identifies high-frame-rate b-roll; actual acquisition/playback speed is not independently calibrated. The broad Winter Storm Uri event also appears in one historical *unscored/unknown-label* Dallas clip, but the Oklahoma NOAA source/site is distinct and no old eight-clip example was used in model fitting/evaluation. Remove the NOAA group in a sensitivity interpretation and the refit still gets no correct classification on the remaining clips.
- Labels are single manual visual/provenance review, not double-reviewed field truth. Extremely low-visibility footage, blowing powder and uncertain frames were excluded. Fixed-position snow fence, road footage, night freeway, hard rain and post-snow road are included, but this is not a representative fixed municipal CCTV corpus.

## Frozen external results

Balanced group macro accuracy is the mean of the per-class mean of within-group fractions correctly classified, with an abstention counted as a failure. No confidence claims are inferred from these convenience-sampled groups.

| Model | Correct clips | Misclassified | Abstained | Clip coverage | Balanced group macro accuracy |
|---|---:|---:|---:|---:|---:|
| Original spotlight detector | 3/10 | 7 | 0 | 100% | **43.33%** |
| Frozen learned pilot | 0/10 | 3 | 7 | 30% | **0%** |
| Refit using expanded development | 0/10 | 3 | 7 | 30% | **0%** |

| Fresh evaluation clip (condition) | Spotlight | Prior pilot | Refit |
|---|---|---|---|
| Snow by fence, Kelowna (snow) | no snow | no snow | no snow (.1276) |
| Sapporo street (snow) | snow | abstain | abstain |
| NOAA Oklahoma road (snow) | snow | no snow | no snow (.1123) |
| Shenzhen street (rain) | snow | snow | snow (.9895) |
| Tokyo night street (rain) | snow | abstain | abstain |
| Shanghai moving street (clear) | snow | abstain | abstain |
| Australia rain splashes (rain) | no snow | abstain | abstain |
| San Francisco highway bend (night traffic) | snow | abstain | abstain |
| San Francisco bridge (night traffic, same source creator) | snow | abstain | abstain (.5495) |
| Ljubljana roadside piles after snow (ground snow) | snow | abstain | abstain |

Zero correct on the three snow groups and zero on five non-snow groups. Descriptive Wilson 95% intervals for group *all clips correct* are approximately 0–56.1% and 0–43.4% respectively. Groups are not a random distribution sample, so these are not deployment error-rate confidence guarantees.

**Why the mechanism fails:** Post-hoc analysis (no retuning) shows the four-feature vector can be very small on light snow in difficult backgrounds, while heavy rain produces extremely strong temporal activity. The motion gate also rejects mobile/low-texture/headlight-dominated scenes (e.g. Sapporo 0/27 valid pairs, highway bend 1/794, rainy road surface 0/72). A high learned score can mean rain, while a confident low score can mean visible snow. The data explicitly falsify the assumption that this simple bright-motion representation generalizes to real road-facing conditions. Keep both models as research baselines only. Neither should drive road-clearing dispatch, alarms, visibility claims or sales claims.

## Source acquisition and audit

`catalog.json` is the frozen source/attribution/rights/label/group ledger including excluded sources. `gate.json` is the pre-fit data checks, `pts-check.txt` records actual decoded PTS status, `freeze.json` binds catalog/protocol/code, `result.json` saves all numerical outputs and `refit-weights.json` saves the failed model.

Research dataset alternatives examined:
- [AAU RainSnow](https://vbn.aau.dk/en/datasets/aau-rainsnow-traffic-surveillance-dataset/) includes 22 videos/7 intersections; [Kaggle metadata](https://www.kaggle.com/datasets/aalborguniversity/aau-rainsnow) reports CC BY 4.0, but accessible file listing exposes sparsely sampled annotated PNGs, not a verified contiguous clip. No stills passed off as video.
- [VIRADA](https://zenodo.org/records/4715681) is a 215-hour rain-oriented two-site surveillance corpus, huge archives; not acquired.
- [DSERT-RoLL](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL) CC BY 4.0, 286 GB, snow metadata clustered on one date. Not acquired.
- [Slovak road dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC11685662/) CC BY, 1.7 TB with daylight/rain-fog/twilight categories, not selected because no direct snowfall class.
- [TSBOW](https://github.com/SKKUAutoLab/TSBOW) noncommercial/no-derivatives; [RoadSC](https://viscoda.com/index.php/en/downloads-en/roadsc-dataset) noncommercial/share-alike; excluded. No gated, proprietary or customer camera source was used.
- [SnowRef-Drive](https://www.nature.com/articles/s41597-026-07884-y) reconstructs frames from public third-party YouTube videos; public accessibility does not establish commercial model reuse rights. Excluded.

For a new candidate, obtain a new set of independently reviewed, temporally contiguous cameras across multiple sites, creators and winter events—not this evaluation set. The catalog CLI validates declared rights, source hash, role/group identity, previous-clip leakage and coverage requirements, and the local review CLI outputs a contact sheet plus deliberately unlabelled JSON. A reviewer still must play the source video and establish rights, label, site/event, camera, lighting and role.

```bash
# From repository root; OpenCV 4.10.0, NumPy 2.2.4 and FFmpeg are used.
python -m snowlab.ml_external.review /path/to/candidate.webm /tmp/local-review
python -m snowlab.ml_external.catalog snowlab/ml_external/catalog.json --media /path/to/media --decode
python -m unittest snowlab.ml_external.test_catalog -v
python -m snowlab.ml_external.run snowlab/ml_external/catalog.json /path/to/media . /tmp/refit-replay snowlab/ml_external/freeze.json
```

Retrieve the pinned downloaded media from the original URLs into a local ignored folder; verify their hashes. The two derivative file names use their corresponding parent source URL (not derivative bytes). Obtain them using these exact commands from the media folder:

```bash
ffmpeg -v error -xerror -nostdin -ss 35 -i snowbroll.webm -t 10 -map 0:v:0 -an -fflags +bitexact -flags:v +bitexact -c:v ffv1 -threads 1 -map_metadata -1 -fps_mode passthrough snowbroll-road.mkv
ffmpeg -v error -xerror -nostdin -ss 6 -i winterroad.webm -t 10 -map 0:v:0 -an -fflags +bitexact -flags:v +bitexact -c:v ffv1 -threads 1 -map_metadata -1 -fps_mode passthrough -enc_time_base 1:1000 winterroad-segment.mkv
```

Both derivatives reproduced byte-for-byte. Source video hashes and derived video hashes are distinct and recorded. Use the exact FFmpeg environment if a different build yields different mux bytes.

## Next research gate

Do not lower thresholds to turn this failed benchmark into a win. Design features or a learned spatiotemporal representation that detects persistent local motion trajectories, separates airborne streak morphology from rain splash, and explicitly models camera validity instead of simply discarding large fractions of scenes. These ten clips may become development only. For any new headline, first reserve independent fixed road-camera snow and negative footage from geographically diverse sites, including snow-covered-but-clear, rain/fog/sleet, daytime and night headlights. Require two independent human reviews of active precipitation, not just a snow-covered label, with rights metadata and event grouping. Compare learned candidates to simpler baselines with classwise false positives/misses, coverage and uncertainty. No operational promotion until a substantially larger external dataset establishes reliability.

### Camera-motion and brightness diagnosis (post-hoc; no model changes)

| Visually assessed camera mode | Clips | Distinct groups | Correct | Wrong | Abstain |
|---|---:|---:|---:|---:|---:|
| Fixed or fixed-position | 6 | 5 | 0 | 3 | 3 |
| Moving/panning | 4 | 3 | 0 | 0 | 4 |

One creator appears in both mode rows, so these group counts must not be added. The gate withheld all four moving-camera scenes. But even when the gate passed on a stationary scene, the classifier did not distinguish snow from rain: compact bright-motion feature (log-transformed) was 0.067 on falling snow by the fence, 0 on the NOAA segment and 4.399 on heavy Shenzhen rain; overall bright temporal activity was 0.189, 0 and 4.645 respectively. The trained mean values and coefficients are in the parameter file. At night, the fixed bridge scene passed temporal eligibility (197/197 pairs) but its score was .5495 and so abstained, whereas the highway bend was rejected by the motion/texture gate (1/794). These findings do not identify separate causal contributions of illumination, texture and camera motion, since this is not a matched factorial experiment.

### Attribution details

The ledger links all file descriptions and license terms. Source media are not embedded or redistributed. Commons transcodes were evaluated as downloaded except the two disclosed FFV1 segments. The named original credits include Sarah Stierch (Commons username **Missvain**, Kenwood), Cody Logan, Lukas Beck, Joaquim Baeta, AnRo0002, Nesnad, Ата, Extemporalist, Fumikas Sagisavas, Rose Abrams, NOAA National Severe Storms Laboratory, and idioterna. For the road-splash clip, the creator's exact requested credit is **“Photographs by Gnangarra...commons.wikimedia.org”** ([CC BY 2.5 Australia file page](https://commons.wikimedia.org/wiki/File:Rain_falling_on_road_-_gnangarra.webm)). The two night driving clips credit [YouTube Editor](https://www.youtube.com/user/Editor) and have historical Commons manual license reviews on 2013-02-03 ([highway bend](https://commons.wikimedia.org/wiki/File:Cars_driving_at_night.webm), [bridge](https://commons.wikimedia.org/wiki/File:Traffic_on_bridge_at_night.webm)). The [NOAA original Flickr record](https://www.flickr.com/photos/noaanssl/50953047708/) was imported under the US NOAA public-domain designation, and the [Ljubljana source](https://commons.wikimedia.org/wiki/File:Two_Weeks_After_Snowfall.webm) was manually checked against its then-CC BY 3.0 YouTube license in 2016. We do not imply any creator endorses the project.

The complete first run and rerun reproduced `refit-weights.json` and `result.json` byte-for-byte. The local review CLI was tested on the Sapporo clip and produced a contact sheet and blank annotation record; neither raw video nor the contact sheet is part of this artifact.
