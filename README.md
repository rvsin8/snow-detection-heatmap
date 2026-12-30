# Snow Detection Heatmap

OpenCV experiments for reviewing winter street-camera footage: image activity, visibility proxies, vehicle motion and gaps in recorded observations. The local review tools do not measure snowfall rate or certify road safety.

![Coverage diagram of 91 archived detector records, highlighting the largest time gap](observations/coverage.svg)

*Generated from the archived CSV; not a live weather report.*

## Run locally

Python 3.11+ for the headless research and ingestion tools; Node 18+ for the offline log viewer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt

# Explicit synthetic recorded-video demo (no camera access):
python -m liveops.demo --port 8765
# Open http://127.0.0.1:8765/; Ctrl-C stops the service.
```

- [Live Desk](liveops/README.md): explicit local file/device/RTSP configuration, stale/unknown measurements, reconnect, review and unsigned export. No automatic dispatch.
- [Snow Observatory](observations/README.md): inspect the 91-record log, time gaps and invalid-range values. Build with `node observations/build.mjs`.
- [Operations review desk](product/README.md): import offline evidence reports and export a local incident packet. Build with `python product/build_desk.py /tmp/snowfield-ops.html`.
- [Original webcam prototype](main.py): separate GUI entry point. It opens camera 0 when invoked; use only with authorization. In a separate environment, install the GUI OpenCV wheel (`opencv-python==4.12.0.88`, `numpy==2.2.4`), not both GUI and headless wheels. The archived CSV's origin is unverified; the old logger is not connected to this entry point.

## Research result and limits

The [external held-out ML test](snowlab/ml_external/README.md) used ten fresh clips. Both learned models scored **0%** group-balanced accuracy with abstentions counted as errors; the original motion baseline scored **43.33%**. Neither is a validated weather classifier. The failed learned models are not used in the live desk. The [first ML pilot](snowlab/ml/README.md) and [weather/vehicle benchmarks](benchmarks/README.md) preserve earlier results, provenance and limitations.

Run offline checks with `python -m unittest discover -s tests -v`, `python -m unittest liveops.test_live liveops.test_supervisor -v`, and `node --test observations/*.test.cjs product/*.test.cjs snowlab/replay.test.cjs`. [Research replay and protocols](snowlab/README.md).

Camera hardware, RTSP, graphical browser behavior, customers and independently measured weather reliability remain unverified.
