"""Pair exact observed frames and report coverage alongside selective accuracy."""
import argparse
import json
from pathlib import Path
from .metrics import snow_present

def paired_report(baseline,candidate,threshold,exclude_ids=()):
    for key in ("manifest_sha256","protocol_sha256","opencv_version","baseline_git_blobs"):
        if baseline[key]!=candidate[key]:raise ValueError("run provenance mismatch: "+key)
    a=baseline["results"]["baseline"]["clips"]
    b=candidate["results"]["candidate"]["clips"]
    by_id={c["id"]:c for c in b}
    if len(by_id)!=len(b) or {c["id"] for c in a}!=set(by_id):raise ValueError("clip identity mismatch")
    pairs=[]
    for x in a:
        y=by_id[x["id"]]
        for k in ("media_sha256","storm_id","condition","split","kind","timestamp_policy","frame_size"):
            if x[k]!=y[k]:raise ValueError("matched clip metadata mismatch: "+k)
        sig=lambda c:[(r["frame"],r["time_s"],r["frame_sha256"]) for r in c["rows"]]
        if sig(x)!=sig(y):raise ValueError("decoded frame mismatch: "+x["id"])
        if x["id"] in exclude_ids:continue
        true=snow_present(x["condition"])
        def extract(c):
            value=c["mean_snow_proxy_pct"]
            predicted=None if value is None else value>=threshold
            return {"mean_snow_proxy_pct":value,"valid_fraction":c["valid_frame_fraction"],"frames":c["frames"],
                    "prediction":predicted,"correct":None if true is None or predicted is None else predicted==true}
        pairs.append({"clip":x["id"],"split":x["split"],"storm_id":x["storm_id"],"condition":x["condition"],
                      "reference":true,"baseline":extract(x),"candidate":extract(y)})
    splits={}
    for split in ("development","evaluation","synthetic"):
        selected=[p for p in pairs if p["split"]==split];known=[p for p in selected if p["reference"] is not None]
        stats={}
        for name in ("baseline","candidate"):
            classified=[p for p in known if p[name]["prediction"] is not None]
            correct=sum(p[name]["correct"] is True for p in classified)
            stats[name]={"labeled":len(known),"classified":len(classified),"abstained":len(known)-len(classified),
                         "correct":correct,"selective_accuracy":correct/len(classified) if classified else None,
                         "correct_fraction_all_labeled":correct/len(known) if known else None,
                         "coverage":len(classified)/len(known) if known else None}
        strata={"both_correct":0,"baseline_only_correct":0,"candidate_only_correct":0,"neither_correct":0,"candidate_abstains":0,"baseline_abstains":0}
        for p in known:
            x,y=p["baseline"]["correct"],p["candidate"]["correct"]
            if x is None:strata["baseline_abstains"]+=1
            if y is None:strata["candidate_abstains"]+=1
            if x is None or y is None:continue
            strata["both_correct" if x and y else "baseline_only_correct" if x else "candidate_only_correct" if y else "neither_correct"]+=1
        splits[split]={"unknown_labels":len(selected)-len(known),**stats,"paired":strata}
    return {"schema_version":1,"protocol_sha256":baseline["protocol_sha256"],"manifest_sha256":baseline["manifest_sha256"],
            "opencv_version":baseline["opencv_version"],"threshold_pct":threshold,"excluded_ids":sorted(exclude_ids),
            "decoded_frames_verified":sum(x["frames"] for x in a),"splits":splits,"clips":pairs}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path);p.add_argument("candidate",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--exclude",action="append",default=[])
    args=p.parse_args()
    protocol=json.loads((Path(__file__).parent/"protocol.json").read_text())
    a,b=[json.loads(path.read_text()) for path in (args.baseline,args.candidate)]
    output=paired_report(a,b,protocol["snow_present_threshold_pct"],tuple(args.exclude))
    args.output.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output["splits"],indent=2))
if __name__=="__main__":main()
