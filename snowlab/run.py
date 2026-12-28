"""Run frozen baseline or candidate against a declared video manifest."""
import argparse
import cv2
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from detectors.snow_detector import SnowDetector
from detectors.vehicle_counter import VehicleCounter
from detectors.visibility_analyzer import VisibilityAnalyzer
from .manifest import load_manifest,sha256
from .metrics import confusion,crossing_match,visibility_match

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASELINE={
    "detectors/snow_detector.py":"d4a2197d6d37f1ef215339cf6737c64d19096735",
    "detectors/vehicle_counter.py":"efda7f4117aa9349f65c0693c6d90d4278ecfce2",
    "detectors/visibility_analyzer.py":"2958c9f3d839f4f42011d57ff55720436d150176"
}
def git_blob(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()

class Baseline:
    def __init__(self,shape,clip):
        h,w=shape[:2]
        self.snow=SnowDetector();self.visibility=VisibilityAnalyzer()
        self.vehicles=VehicleCounter(line_y=int(h*clip.get("line_y_fraction",.6)))
    def process(self,frame,t):
        # Baseline crossing cooldown is kept intact; only wall time replaced by media time.
        import detectors.vehicle_counter as original
        original_time=original.time
        original.time=SimpleNamespace(time=lambda:t)
        try:
            enhanced,_,snow=self.snow.process(frame)
            v,_=self.vehicles.process(enhanced);vis=self.visibility.process(enhanced)
        finally:original.time=original_time
        return {"snow_proxy_pct":float(snow["intensity_pct"]), "visibility_proxy":vis["visibility_score"],
                "visibility_interval_m":None,"visibility_status":"uncalibrated proxy",
                "crossings":[{"time_s":t,"direction":"unknown"} for _ in range(v["crossings_this_frame"])],
                "valid":True}

def analyze(clip,engine_name,protocol):
    cap=cv2.VideoCapture(clip["resolved_path"])
    if not cap.isOpened():raise ValueError("cannot read clip "+clip["id"])
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not isfinite(fps) or fps<=0:cap.release();raise ValueError("invalid media FPS")
    mode=clip.get("timestamp_policy","media_pts")
    if mode not in ("media_pts","explicit_cfr"):raise ValueError("unknown timestamp policy")
    engine=None;rows=[];events=[];previous=-1;origin=None;idx=0;size=None;decoded_size=None
    lo,hi=clip.get("evaluation_interval_s",[0,float("inf")])
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if mode=="media_pts":
                pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not isfinite(pts) or pts<0:raise ValueError("invalid media PTS")
                if origin is None:origin=pts
                t=pts-origin
            else:t=idx/fps
            if t<=previous:raise ValueError("non-increasing media timestamps; declare CFR only if source checked")
            previous=t
            if t>hi:break
            raw_hash=hashlib.sha256(frame.tobytes()).hexdigest()
            decoded_size=[frame.shape[1],frame.shape[0]]
            scale=min(1.,protocol["processing_max_edge"]/max(decoded_size))
            if scale<1:frame=cv2.resize(frame,(round(decoded_size[0]*scale),round(decoded_size[1]*scale)),interpolation=cv2.INTER_AREA)
            if engine is None:
                size=[frame.shape[1],frame.shape[0]]
                if engine_name=="baseline":engine=Baseline(frame.shape,clip)
                elif engine_name=="candidate":
                    from .candidate import Candidate
                    engine=Candidate(frame.shape,clip)
                elif engine_name=="guarded":
                    from .guarded_tracker import GuardedCandidate
                    engine=GuardedCandidate(frame.shape,clip)
                else:raise ValueError("unknown engine")
            readout=engine.process(frame,t)
            row={"frame":idx,"time_s":t,**readout}
            row["frame_sha256"]=raw_hash
            if t>=lo:
                rows.append(row);events.extend(row["crossings"])
            idx+=1
    finally:cap.release()
    if not rows:raise ValueError("no frames in selected interval")
    eligible=[r for r in rows if r["time_s"]>=lo+protocol["warmup_seconds"]]
    scored=[r["snow_proxy_pct"] for r in eligible if r["valid"] and r["snow_proxy_pct"] is not None]
    coverage=len(scored)/len(eligible) if eligible else 0.
    admissible=bool(scored) and coverage>=protocol["minimum_valid_frame_fraction"]
    truth=clip.get("truth",{})
    return {"id":clip["id"],"storm_id":clip["storm_id"],"condition":clip["condition"],"split":clip["split"],
            "kind":clip["kind"],"media_sha256":clip["sha256"],"media_filename":Path(clip["path"]).name,
            "source_url":clip.get("source_url"),"license":clip.get("license"),"label_basis":clip.get("label_basis"),
            "timestamp_policy":mode,"fps_metadata":fps,"frame_size":size,"decoded_frame_size":decoded_size,"frames":len(rows),"eligible_frames":len(eligible),"scored_frames":len(scored),"valid_frame_fraction":coverage,
            "mean_snow_proxy_pct":fsum(scored)/len(scored) if admissible else None,
            "median_snow_proxy_pct":median(scored) if admissible else None,
            "crossing_count":len(events),"crossing_metrics":crossing_match(events,truth["crossings"],protocol["crossing_match_tolerance_s"]) if "crossings" in truth else None,
            "visibility_metrics":visibility_match(rows,truth["visibility_m"]) if "visibility_m" in truth else None,
            "rows":rows}

def run(manifest,engines=("baseline","candidate")):
    cv2.setNumThreads(1)
    for p,expected in BASELINE.items():
        if git_blob(ROOT/p)!=expected:raise ValueError("frozen baseline changed: "+p)
    protocol=json.loads((HERE/"protocol.json").read_text())
    doc=load_manifest(manifest)
    results={}
    for engine in engines:
        records=[analyze(clip,engine,protocol) for clip in doc["clips"]]
        summary={}
        for split in ("development","evaluation","synthetic"):
            selected=[c for c in records if c["split"]==split]
            summary[split]={**confusion(selected,protocol["snow_present_threshold_pct"]),
                "clip_count":len(selected),"storm_groups":len({c["storm_id"] for c in selected}),
                "status":"not evaluated" if not selected else ("synthetic regression only" if split=="synthetic" else "descriptive development" if split=="development" else "held-out scored per declared groups; independent verification still required")}
        results[engine]={"summary":summary,"clips":records}
    return {"schema_version":1,"protocol_sha256":sha256(HERE/"protocol.json"),"manifest_sha256":sha256(manifest),
            "opencv_version":cv2.__version__,"baseline_git_blobs":BASELINE,"results":results}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--engine",choices=["baseline","candidate","guarded","both"],default="both")
    args=p.parse_args()
    report=run(args.manifest,("baseline","candidate") if args.engine=="both" else (args.engine,))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
    for engine,data in report["results"].items():print(engine,json.dumps(data["summary"],indent=2))
if __name__=="__main__":main()
