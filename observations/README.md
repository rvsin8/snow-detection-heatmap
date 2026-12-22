# Snow Observatory: review the archived log

![Archived detector observations on a real-time axis, with a 3 hour 23 minute gap between records](coverage.svg)

*Coverage diagram generated from the checked-in CSV. It is not a screenshot or a weather report.*

Here, a blank on the timeline is an observation about **coverage**, not about the weather.

The saved CSV has 91 timestamped detector records. The largest interval between records is **3h 23m 26s**. Nine raw intensity readings are above the current detector's expected 100% bound. Visibility hits its 100 ceiling in 83 of 91 records. No camera frames, labelled conditions, camera location, or confirmed provenance for this CSV are present. The current OpenCV entry point does not call the included CSV logger. These facts do not establish snow accumulation, visibility distance, detector confidence, or road safety.

## Open the review

Use Node 18+ to build, then open the generated file in a browser. Nothing is hosted or sent anywhere.

```sh
node observations/build.mjs
# Open observations/dist/index.html in a browser.
node --test observations/*.test.cjs
```

The workbench labels chart ticks by elapsed time from the visible UTC start and gives the exact visible UTC endpoints. A one-row log lists only its one timestamp. The chart uses real time rather than evenly spaced record indexes, shades intervals greater than 90 seconds, and draws no connecting line across them. You can zoom around a selected observation, inspect its recorded values and preceding interval, filter audit flags, or open your own matching CSV locally. The 90-second rule is a review convention, not proof of an outage. The original logger's one-per-minute intent motivates it; the origin of this exact log remains unknown.

The small offline frontend is original browser JavaScript and CSS, separate from the Python camera pipeline. Runtime dependencies: none. It does not alter video, logs, or detector logic. It accepts the simple six-field exporter format only, refuses invalid or out-of-order timestamps, and leaves invalid-range but numeric observations visible for review.
