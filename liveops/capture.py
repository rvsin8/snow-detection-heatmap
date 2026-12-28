"""Private child process. Source credentials only in inherited private env.
The parent suppresses all stderr (including backend logs) and enforces timeouts.
"""
import base64
import hashlib
import json
import math
import os
import sys
import time
import cv2
from snowlab.candidate import Candidate

MAX_JPEG=512*1024

def emit(obj):
    sys.stdout.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")
    sys.stdout.flush()

def worker(config):
    cv2.setNumThreads(1)
    if hasattr(cv2,"setLogLevel"):cv2.setLogLevel(0)
    kind=config["kind"];source=config["source"]
    if kind=="rtsp":
        cap=cv2.VideoCapture(source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,int(config["connect_timeout_s"]*1000),cv2.CAP_PROP_READ_TIMEOUT_MSEC,int(config["frame_timeout_s"]*1000)])
    else:cap=cv2.VideoCapture(source)
    if not cap.isOpened():cap.release();emit({"type":"error","reason":"Source unavailable"});return 2
    emit({"type":"opened"})
    fps=cap.get(cv2.CAP_PROP_FPS) if kind=="file" else None
    if kind=="file" and (not math.isfinite(fps) or fps<=0 or fps>1000):
        cap.release();emit({"type":"error","reason":"Recorded source lacks usable frame rate"});return 2
    start=time.monotonic();last_emitted=-math.inf;idx=0;candidate=None;last_pts=-1.
    period=1/config["capture_fps"]
    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                emit({"type":"eof" if kind=="file" else "error","reason":"Recording ended" if kind=="file" else "Source read unavailable"})
                return 0 if kind=="file" else 2
            # Pace recorded inputs at nominal metadata FPS. Actual PTS is reported
            # only when the decoder supplies a strictly increasing measured value.
            source_pts=None
            if kind=="file":
                target=start+idx/fps
                if target>time.monotonic():time.sleep(target-time.monotonic())
                pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if math.isfinite(pts) and pts>=0 and pts>last_pts:source_pts=pts;last_pts=pts
            idx+=1
            elapsed=time.monotonic()-start
            if elapsed-last_emitted+1e-6<period:continue
            last_emitted=elapsed
            h,w=frame.shape[:2];scale=min(1.,config["max_edge"]/max(h,w))
            if scale<1:frame=cv2.resize(frame,(max(2,round(w*scale)),max(2,round(h*scale))),interpolation=cv2.INTER_AREA)
            if candidate is None:candidate=Candidate(frame.shape,{"fixed_camera":config["fixed_camera"]})
            output=candidate.process(frame,elapsed)
            ok,jpg=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,72])
            if not ok or jpg.nbytes>MAX_JPEG:
                emit({"type":"error","reason":"Preview encoding exceeds bound"});return 2
            raw=jpg.tobytes()
            # Camera live receipt time is stamped by parent; no fabricated capture UTC.
            emit({"type":"frame","jpeg_b64":base64.b64encode(raw).decode("ascii"),
                  "jpeg_sha256":hashlib.sha256(raw).hexdigest(),"processed_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest(),
                  "size":[frame.shape[1],frame.shape[0]],"source_pts_s":source_pts,
                  "valid":output["valid"],"proxy_pct":output["snow_proxy_pct"],
                  "measurement_reason":output["snow_status"],
                  "visibility_status":output["visibility_status"]})
    finally:cap.release()

if __name__=="__main__":
    try:
        cfg=json.loads(os.environ.pop("SNOWFIELD_CAPTURE_CONFIG"))
        sys.exit(worker(cfg))
    except BrokenPipeError:sys.exit(1)
    except Exception:
        try:emit({"type":"error","reason":"Capture or analysis unavailable"})
        except Exception:pass
        sys.exit(2)
