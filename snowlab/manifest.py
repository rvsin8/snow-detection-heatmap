import hashlib
import json
import math
from pathlib import Path

CONDITIONS = {"clear", "rain", "snow", "light_snow", "heavy_snow", "unknown"}
SPLITS = {"development", "evaluation", "synthetic"}
KINDS = {"real", "synthetic"}

def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def finite(x):
    return isinstance(x, (int,float)) and not isinstance(x,bool) and math.isfinite(x)

def load_manifest(path):
    path=Path(path).resolve()
    doc=json.loads(path.read_text())
    if doc.get("schema_version") != 1 or not isinstance(doc.get("clips"),list) or not doc["clips"]:
        raise ValueError("expected schema_version 1 and nonempty clips")
    ids,hashes,group_splits=set(),set(),{}
    for clip in doc["clips"]:
        fields=("id","storm_id","split","path","sha256","condition","kind")
        if not all(isinstance(clip.get(k),str) and clip[k].strip() for k in fields):
            raise ValueError(f"missing clip identity/provenance: {clip.get('id')}")
        if clip["id"] in ids or clip["sha256"] in hashes:
            raise ValueError("duplicate clip ID or media hash")
        ids.add(clip["id"]);hashes.add(clip["sha256"])
        sp,kind=clip["split"],clip["kind"]
        if sp not in SPLITS or kind not in KINDS or clip["condition"] not in CONDITIONS:
            raise ValueError("unknown split, media kind, or condition")
        if (kind=="synthetic") != (sp=="synthetic"):
            raise ValueError("synthetic data must stay in a separate synthetic split")
        if group_splits.setdefault(clip["storm_id"],sp)!=sp:
            raise ValueError("storm leakage across splits")
        if kind=="real" and not all(isinstance(clip.get(k),str) and clip[k].strip() for k in ("source_url","license","label_basis")):
            raise ValueError("real footage needs source, license and label basis")
        if sp=="evaluation" and clip["condition"]=="unknown":
            raise ValueError("held-out evaluation clips require predeclared condition labels")
        p=(path.parent/clip["path"]).resolve()
        if not p.is_file() or sha256(p)!=clip["sha256"]:
            raise ValueError(f"missing or hash-mismatched clip: {clip['id']}")
        clip["resolved_path"]=str(p)
        if "evaluation_interval_s" in clip:
            a,b = clip["evaluation_interval_s"]
            if not finite(a) or not finite(b) or a<0 or b<=a:
                raise ValueError("invalid evaluation interval")
        truth=clip.get("truth",{})
        if not isinstance(truth,dict):
            raise ValueError("truth must be an object")
        if "crossings" in truth:
            if not isinstance(truth["crossings"],list):raise ValueError("crossings must be a list")
            for event in truth["crossings"]:
                if not finite(event.get("time_s")) or event["time_s"]<0 or event.get("direction") not in ("up","down","unknown"):
                    raise ValueError("invalid crossing truth")
        if "visibility_m" in truth:
            for event in truth["visibility_m"]:
                if not finite(event.get("time_s")) or event["time_s"]<0 or not finite(event.get("distance_m")) or event["distance_m"]<0:
                    raise ValueError("invalid visibility truth")
    return doc
