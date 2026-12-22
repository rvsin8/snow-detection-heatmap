"""Fit and evaluate the frozen grouped footage pilot; no automatic download."""
import argparse
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
from .model import digest,extract,train,predict,decision
HERE=Path(__file__).resolve().parent

def read_manifest(manifest,media):
    d=json.loads(manifest.read_text())
    groups={};hashes=set()
    for c in d["clips"]:
        if c["sha256"] in hashes:raise ValueError("duplicate clip")
        hashes.add(c["sha256"])
        if c["role"] not in ("train","evaluation","excluded"):raise ValueError("invalid role")
        if c["role"]=="excluded":continue
        if c["license"]!="CC0" and not c["license"].startswith("CC BY "):raise ValueError("license not eligible")
        if c["condition"] not in ("snow","rain","clear"):raise ValueError("unknown label")
        if c["group"] in groups and groups[c["group"]]!=c["role"]:raise ValueError("group leakage")
        groups[c["group"]]=c["role"]
        if c["sha256"]!=digest(media/c["path"]):raise ValueError("media hash mismatch")
    return d

def label(c):return "snow" if c["condition"]=="snow" else "no_snow"
def counts(rows):
    vals={}
    for cls in ("snow","no_snow"):
        r=[r for r in rows if r["truth"]==cls]
        g={x["group"] for x in r}
        vals[cls]={"clips":len(r),"groups":len(g),"classified":sum(x["decision"] is not None for x in r),"correct":sum(x["decision"]==cls for x in r)}
    total=sum(x["clips"] for x in vals.values()); classified=sum(x["classified"] for x in vals.values())
    return {"classes":vals,"coverage":classified/total if total else None,
            "balanced_accuracy_classified":sum(x["correct"]/x["classified"] for x in vals.values())/2 if all(x["classified"] for x in vals.values()) else None,
            "balanced_accuracy_abstention_is_error":sum(x["correct"]/x["clips"] for x in vals.values())/2 if all(x["clips"] for x in vals.values()) else None}

def ensure_minimum(rows,role,min_groups):
    for cls in ("snow","no_snow"):
        if len({c["group"] for c in rows if label(c)==cls})<min_groups:
            raise ValueError(f"insufficient {role} {cls} groups")

def run(manifest,media,baseline_root,out):
    cv2.setNumThreads(1)
    doc=read_manifest(manifest,media)
    training=[c for c in doc["clips"] if c["role"]=="train"]
    evaluation=[c for c in doc["clips"] if c["role"]=="evaluation"]
    ensure_minimum(training,"train",2);ensure_minimum(evaluation,"evaluation",1)
    tx=[]
    def get(c):
        return {"id":c["id"],"group":c["group"],"truth":label(c),**extract(media/c["path"],baseline_root)}
    for c in training:
        x=get(c);tx.append(x)
        print("train",x["id"],x["valid_pairs"],x["pairs"],flush=True)
    usable=[c for c in tx if c["features"] is not None]
    for cls in ("snow","no_snow"):
        if len({c["group"] for c in usable if c["truth"]==cls})<2:raise ValueError("insufficient usable training groups")
    group_size=Counter((c["truth"],c["group"]) for c in usable)
    class_groups=Counter(k[0] for k in group_size)
    weights=[.5/group_size[c["truth"],c["group"]]/class_groups[c["truth"]] for c in usable]
    model=train([c["features"] for c in usable],[c["truth"]=="snow" for c in usable],weights)
    model["training_manifest_sha256"]=digest(manifest)
    model["protocol_sha256"]=digest(HERE/"protocol.json")
    model["code_sha256"]=digest(HERE/"model.py")
    model["training_ids"]=[c["id"] for c in usable]
    model["model_status"]="pilot only; score is not a calibrated probability"
    out.mkdir(parents=True,exist_ok=True)
    modelpath=out/"weights.json"
    # Persist exact model before touching numeric evaluation features.
    modelpath.write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    frozen_model_hash=digest(modelpath)
    ev=[]
    for c in evaluation:
        x=get(c);ev.append(x);print("eval",x["id"],x["valid_pairs"],x["pairs"],flush=True)
    for x in tx+ev:
        x["score"]=predict(model,x["features"])
        x["decision"]=decision(x["score"])
        x["baseline_decision"]="snow" if x["baseline_proxy_pct"]>=.025 else "no_snow"
    assert frozen_model_hash==digest(modelpath)
    report={"model_sha256_before_eval":frozen_model_hash,"manifest_sha256":digest(manifest),"protocol_sha256":digest(HERE/"protocol.json"),"opencv":cv2.__version__,"numpy":np.__version__,"training":tx,"evaluation":ev,"evaluation_model":counts(ev),"evaluation_baseline":counts([{**r,"decision":r["baseline_decision"]} for r in ev]),"training_model":counts(tx)}
    (out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"evaluation_model":report["evaluation_model"],"evaluation_baseline":report["evaluation_baseline"]},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("manifest","media","baseline_root","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.manifest,a.media,a.baseline_root,a.out)
