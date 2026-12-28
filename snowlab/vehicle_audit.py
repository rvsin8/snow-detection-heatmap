"""Independent event matching audit, preserving the frozen ordered metric.

Global direction-aware matching imposes chronological order even when two cars
cross in opposite directions nearly simultaneously. The separately labeled
sensitivity calculation matches each direction independently, so simultaneous
opposite directions cannot suppress an otherwise valid match. No detector is
changed by this scoring audit.
"""
import argparse
import json
from pathlib import Path
from .metrics import crossing_match

def stratified_direction(pred,truth,tolerance):
    if not truth or any(e["direction"] not in ("up","down") for e in truth):return None
    groups=[crossing_match([e for e in pred if e["direction"]==d],
                          [e for e in truth if e["direction"]==d],tolerance)["event_match"] for d in ("up","down")]
    n=sum(g["matched"] for g in groups); err=sum((g["mean_abs_time_error_s"] or 0)*g["matched"] for g in groups)
    return {"matched":n,"extra":len(pred)-n,"missed":len(truth)-n,"mean_abs_time_error_s":err/n if n else None}

def audit(manifest,reports,tol=.75):
    data=json.loads(Path(manifest).read_text());truths={c["id"]:c["truth"]["crossings"] for c in data["clips"]}
    from .manifest import sha256
    expected=sha256(manifest);row_sigs={};summary={}
    for path in reports:
        r=json.loads(Path(path).read_text())
        if r["manifest_sha256"]!=expected:raise ValueError("manifest hash mismatch")
        for engine,result in r["results"].items():
            for c in result["clips"]:
                sig=[(z["frame"],z["time_s"],z["frame_sha256"]) for z in c["rows"]]
                if c["id"] in row_sigs and sig!=row_sigs[c["id"]]:raise ValueError("decoded frame mismatch")
                row_sigs[c["id"]]=sig
                events=[e for z in c["rows"] for e in z["crossings"]]
                truth=truths[c["id"]]; frozen=crossing_match(events,truth,tol)
                if frozen!=c["crossing_metrics"]:raise ValueError("frozen event result mismatch")
                summary.setdefault(c["id"],{})[engine]={"frames":c["frames"],"reference_count":len(truth),
                    "predicted_count":len(events),"reference_events":truth,"predicted_events":events,
                    "frozen_ordered_metrics":frozen,"direction_stratified_sensitivity":stratified_direction(events,truth,tol)}
    return {"manifest_sha256":expected,"tolerance_s":tol,"notes":"Vehicle-only small fixture; same-source exploratory diagnostic, not snow scores. Annotations by one reviewer; motion candidates not classified vehicles.",
            "results":summary}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);p.add_argument("output",type=Path);p.add_argument("reports",type=Path,nargs="+")
    a=p.parse_args();data=audit(a.manifest,a.reports);a.output.write_text(json.dumps(data,indent=2)+"\n")
if __name__=="__main__":main()
