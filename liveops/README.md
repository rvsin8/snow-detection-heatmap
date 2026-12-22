# Snowfield Live Desk — local ingestion pilot

A runnable **local** service for a snow contractor or commercial property manager with explicitly authorized camera sources. It captures real frames, shows receipt freshness and an experimental image-activity proxy, maintains a bounded operator review queue, and exports unsigned review records. It does **not** certify snowfall rate, visibility distance, road safety, service completion, or contractual evidence; no automatic dispatch/contact occurs.

The service has no synthetic fallback. It will not scan networks, discover cameras/devices, guess endpoints, generate fake live frames, or silently use a test video. Unknown, stale, invalid and ended measurements are explicitly unavailable rather than "clear". The prior trained-model pilot and research benchmark remain unchanged; the live app uses the prior conservative OpenCV Candidate **image proxy**, which is not a validated production weather classifier.

## Start with an explicit synthetic-only demo

From the repository root, Python 3.11+ with OpenCV/NumPy installed:

```sh
python3 -m pip install -r requirements-lab.txt
python3 -m liveops.demo --port 8765
```

Open `http://127.0.0.1:8765/` on the **same machine**. This explicit demo command creates a short synthetic AVI in a temporary directory, launches the real service pointed at that file, and removes the fixture on exit. The ordinary server does not generate test media. Stop with Ctrl-C.

To run the actual service:

```sh
python3 -m liveops.server --config /path/to/your-local-config.json --port 8765
```

The `--config` argument is mandatory; the server binds only to numeric IPv4 loopback `127.0.0.1`. Choose a local port, or 0 for an available port (the ready line prints the actual URL). No external connection or reverse proxy is configured. This development service is a local, single-operator trust boundary, **not** internet-facing authentication.

## Configure one or more authorized sources

Copy and edit the structure in `example-config.json` without putting sensitive source credentials in the repository. Include an explicit local `review_policy_path`; the prior `product/ops-policy.json` is an unvalidated starter **review policy**, not a trained prediction or safety threshold. You may prepare a different policy with finite configurable image-activity on/off percentages, opening/closing durations and evidence-gap duration. The service records the exact policy file SHA-256 and displays only the fields it actually uses. Freshness, capture rates, source geometry bound, timeouts, retry timing, and retention settings are also explicit configuration.

A source has a unique `id`, optional site/camera aliases, one kind and one source field:

- `kind: "file"`, `path`: exact local recorded-video path relative to the config, with explicit `loop: true` if repeated playback is desired. File decoding is paced at nominal FPS; available increasing decoder PTS is reported separately. It is **labeled recorded playback**, never a live camera. Missing paths produce unknown/stale/reconnect; no substitute media.
- `kind: "device"`, `device_index`: the one explicit integer device index authorized by the owner. No device list/scan. Hardware and driver permissions must be tested locally; none were accessed in this validation.
- `kind: "rtsp"`, `url_env`: name of a private local environment variable containing the owner-authorized RTSP/RTSPS URI. Use your normal secret input mechanism, not a Git file, chat, literal URL in configuration, or shell history. No URL or credentials stored to disk, printed, exported, or inserted into worker arguments. The private source value is passed only in the capture child's environment, and capture backend stderr is suppressed to prevent accidental URI logs. Other processes with operating-system access to the local user's memory/environment are outside this trust boundary. Actual camera-network access and authentication compatibility remain unverified.

For example, an **owner-provided RTSP configuration entry** (not a live endpoint or embedded secret):

```json
{
  "id": "property-camera",
  "site_alias": "Owner-entered site label",
  "camera_alias": "Owner-entered camera label",
  "kind": "rtsp",
  "url_env": "SNOWFIELD_AUTHORIZED_CAMERA_URL",
  "loop": false,
  "fixed_camera": true,
  "capture_fps": 5,
  "max_edge": 640
}
```

Set `fixed_camera:true` only for a declared stable camera. Even then low-texture translation cannot be independently verified; the image proxy reports its status. Source aliases must not contain URLs or sensitive information. There is no surveyed landmark calibration in this live MVP: visibility is always shown as unknown.

## Architecture and lifecycle

- A separate capture child process per explicit source decodes and analyzes bounded frames using OpenCV. Parent process supervises open/first-frame and frame timeouts, terminates stuck workers, retries with bounded exponential backoff, and shuts down children on service exit. Expected EOF in nonlooping files ends the source instead of reconnecting forever.
- Last-seen UTC is recorded locally when a frame is received by the service; it is not guaranteed camera capture time. A monotonic clock determines freshness. Stale or disconnected data cannot appear as a current measurement. Actual source PTS for recorded files is reported when observed, but nominal playback pacing is approximate.
- Bounded latest JPEG per camera (≤512 KiB; configured decoded processing edge ≤640px), no raw source footage storage. Preview SHA-256 identifies preview bytes; the separate processed BGR digest identifies detector input bytes, not verified authenticity or recording origin. An optional **explicit opt-in** `retain_incident_previews:true` retains one cue-creation preview reference/image (at most 16 previews and 8 MiB per camera, TTL, eviction reported); default off. This may be a last available stale frame, labeled accordingly, and not necessarily the precise beginning of the cue.
- Review cues derive only from actual new image-proxy observations and evidence availability. A sustained on/off threshold uses hysteresis; unavailable observations break continuity, no interpolation across gaps. Distant high observations cannot certify sustained activity. Human review choices stay unsigned; a potential-weather manual check stays pending. Manual checkpoint stores the actual latest captured reference on request, not a claim that an operator inspected a prior displayed image.
- Incident count and closed-incident/preview TTL are bounded by explicit config; old closed cues are evicted with a count, no claim of complete history. Open cues are few (at most one activity and one coverage cue per camera). No persistent database, retention guarantee, or footage archive. Decisions live in service memory until explicit export or expiry/shutdown.
- Browser assets served locally over HTTP. Same-origin Host allowlist, explicit Origin and random per-process review token required for POST, request size bounds, restrictive CSP/no-store, no outbound application calls. This is useful protection from casual cross-origin requests, not multiuser authentication, TLS, tamper-proof logging or customer data isolation. A process with access to local loopback can interact with this local service.

## Operator workflow

1. Open the local desk; inspect source health, measured receipt freshness, latest available preview and explicit unknown states. File sources are marked recorded. Source health is separate from image measurement availability.
2. Select a human-review cue or capture a manual current-frame checkpoint with an explanatory note. If opted in, inspect bounded retained cue preview; otherwise digest only, with separate owner footage if retained. Do not infer snowfall or safety from cues.
3. Save an operator disposition and note. Export the unsigned JSON packet if needed before service exit. It contains site/camera alias, current versus unavailable status, receipt times, source kind (not URL or name/path), review evidence digests, decisions, policy hash and retention statement; no video bytes, credentials, or automatic dispatch/contact.

## Actual validation

```sh
python3 -m unittest liveops.test_live liveops.test_supervisor -v
```

Test environment: Debian OpenCV 4.10.0, NumPy 2.2.4, Python 3.13.5 and Node 24. Actual service entrypoint test serves HTML/CSS/JS via loopback, produces a synthetic recorded AVI, processes and verifies real JPEG bytes, removes the input path to force a failed capture reopen and null current measurement/stale preview, restores the file to obtain confirmed reconnect/data, and executes local checkpoint/review/unsigned export. A Node DOM/event fixture runs the **actual served UI controller against the actual HTTP service**, including a JPEG Blob and human review POST with local Origin/token. This is not a real graphical browser, camera hardware integration, RTSP authentication test, customer pilot or actual weather-validation study. Stalled child process fixtures verify open/read timeout termination. Tests also verify source configurability, initial unknown, explicit policy/digest, no literal URL config, frame/queue bounds, TTL and same-origin refusal.

Initial buyer hypothesis is still a consenting commercial snow contractor/property manager with existing cameras. Before real customers, supervised device/network testing across authorized hardware, privacy review/consent, a validated trained classifier with independent storm/site evaluation, secure role-based auth/TLS, persistent signed audit/storage and operational incident-loss monitoring are required. No customer contacts or sales have been made.
