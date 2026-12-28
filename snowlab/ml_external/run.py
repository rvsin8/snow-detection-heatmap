"""Frozen external validation of existing and refit four-feature Snowfield classifiers."""
import argparse,json,math
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np
from ..ml.model import extract,train,predict,decision
from .catalog import label,validate,hash_file
HERE=Path(__file__).resolve().parent
PILOT_HASH="7949a9a36f8ab39a3424dd107b3a5f5ddc636929b478950c32f3363acaac43f5"
MODEL_HASH="63254e1b763c4d541ea98221fe240af7550724c34bc0e01a996ff1483621eca9"
def wilson(k,n):
    if n==0:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d;r=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [max(0,c-r),min(1,c+r)]
def metrics(rows,decision_key):
    result={}
    for cls in ("snow","no_snow"):
        xs=[x for x in rows if x["truth"]==cls]
        by_group=defaultdict(list)
        for x in xs:by_group[x["group"]].append(x[decision_key])
        n=len(by_group)
        if not n:result[cls]={"groups":0,"clips":0};continue
        correct=sum(v==cls for group in by_group.values() for v in group)
        classified=sum(v is not None for group in by_group.values() for v in group)
        strict=sum(all(v==cls for v in group) for group in by_group.values())
        result[cls]={"groups":n,"clips":len(xs),"correct":correct,"wrong":classified-correct,"abstained":len(xs)-classified,
           "group_macro_accuracy_including_abstentions":sum(sum(v==cls for v in g)/len(g) for g in by_group.values())/n,
           "group_macro_coverage":sum(sum(v is not None for v in g)/len(g) for g in by_group.values())/n,
           "groups_all_clips_correct":strict,"descriptive_wilson95_groups_all_clips_correct":wilson(strict,n)}
    if all(result[c]["groups"] for c in result):
        result["balanced_group_macro_accuracy"]=sum(result[c]["group_macro_accuracy_including_abstentions"] for c in ("snow","no_snow"))/2
    return result

def run(catalog_path,media,repo,out,freeze_path):
    # Never proceed with a mutated protocol/catalog/code or unknown upstream model.
    freeze=json.loads(freeze_path.read_text())
    checks={str(catalog_path.name):catalog_path,"protocol.json":HERE/"protocol.json","catalog.py":HERE/"catalog.py","run.py":HERE/"run.py"}
    for k,fp in checks.items():
        if freeze["sha256"][k]!=hash_file(fp):raise ValueError("frozen input mismatch: "+k)
    pilot_path=repo/"snowlab/ml/weights.json"
    from ..ml import model as module
    if hash_file(pilot_path)!=PILOT_HASH or hash_file(Path(module.__file__))!=MODEL_HASH:
        raise ValueError("not the exact frozen v1 pilot")
    pilot=json.loads(pilot_path.read_text())
    doc=json.loads(catalog_path.read_text());gate=validate(doc,media)
    if not gate["pass"]:raise ValueError("pre-fit data gate blocked: "+", ".join(gate["failures"]))
    cv2.setNumThreads(1)
    def get(c):
        return {"id":c["id"],"group":c["group"],"condition":c["condition"],"scene":c["scene"],"truth":label(c),**extract(media/c["path"],repo)}
    training=[get(c) for c in doc["clips"] if c["role"]=="train"]
    usable=[c for c in training if c["features"] is not None]
    for cls in ("snow","no_snow"):
        if len({x["group"] for x in usable if x["truth"]==cls})<3:
            raise ValueError("at least 3 usable groups per class needed; do not fit/evaluate")
    size=Counter((x["truth"],x["group"]) for x in usable)
    groups=Counter(k[0] for k in size)
    weights=[.5/size[(c["truth"],c["group"])]/groups[c["truth"]] for c in usable]
    m=train([x["features"] for x in usable],[x["truth"]=="snow" for x in usable],weights)
    m.update({"training_ids":[x["id"] for x in usable],"training_catalog_sha256":hash_file(catalog_path),"protocol_sha256":hash_file(HERE/"protocol.json"),"code_sha256":MODEL_HASH,"status":"experimental refit; not deployment validated"})
    out.mkdir(parents=True,exist_ok=False)
    path=out/"weights.json";path.write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    pre_eval_hash=hash_file(path)
    evaluation=[get(c) for c in doc["clips"] if c["role"]=="evaluation"]
    for x in training+evaluation:
        for name,model in ("pilot",pilot),("refit",m):
            x[name+"_score"]=predict(model,x["features"])
            x[name+"_decision"]=decision(x[name+"_score"])
        x["baseline_decision"]="snow" if x["baseline_proxy_pct"]>=.025 else "no_snow"
    assert pre_eval_hash==hash_file(path)
    result={"model_sha256_before_eval":pre_eval_hash,"frozen_pilot_sha256":PILOT_HASH,"catalog_sha256":hash_file(catalog_path),"training":training,"evaluation":evaluation,"metrics":{name:metrics(evaluation,name+"_decision") for name in ("baseline","pilot","refit")},"scope":"Convenience sample; no product safety or superiority claim", "opencv":cv2.__version__,"numpy":np.__version__}
    (out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["metrics"],indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("catalog","media","repo","output","freeze"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.catalog,a.media,a.repo,a.output,a.freeze)
