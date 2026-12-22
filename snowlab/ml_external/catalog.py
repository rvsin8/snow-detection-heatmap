"""Local-only dataset curation. Validate licenses, exact source/media identity and grouping.

A catalog records human visual labels; this program cannot attest their truth or copyright.
"""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
from collections import defaultdict

CLASSES={"snow":"snow","rain":"no_snow","clear":"no_snow","night_clear":"no_snow","ground_snow":"no_snow"}
LICENSES={"CC0","CC BY 2.0","CC BY 2.5","CC BY 2.5 au","CC BY 3.0","CC BY 4.0","Public domain"}
REQUIRED=("id","path","sha256","source_url","download_url","license","license_url","rights_basis","author","creator_key","event_key","camera_key","group","label_basis","condition","role","scene","lighting","camera_motion")
PILOT_IDS={"berlin","ober","snow240","kenwood","jalan","extra47136161","rainchain"}
# Old benchmark source hashes & creator/group prevent holdout reuse from cited benchmark.
OLD_HASHES={
"010ecf242ce461bc3e1f63743641ccc9390e39671322dd025421aff0e41be579",
"c76d0aefb33cc4abb0370ba5cb31c3dd5fc9cac6a94ff0a3455ded35de165661",
"dc1bd916e5e44798e327fc438afda2d8f84fa351f77f44e8ee46becd41087a1f",
"cf1fa4309e6f5154d6bd25963aeba93ee0e2f73c14adb5a50b9c1c2302a472b0",
"91d35ae1a0679d9b9f0c001cfcad0e74b14b972c1122f3b032d54635c9d954d7",
"f15a2299b70fe4f43b87e411ccc05641d34e4dd74139c3247acf61f630e3d3c0",
"cf06a75d2ded4b4b0a4e1fd4be091253e580b38342b26dc5d0afbe4854165d8f",
"82cba23b97f9b17508a76c59ac833b4140184d306dafbfbc23ad658015fa3d0b"}
OLD_SOURCES=("snowfall_in_himachal","rain_in_thiruvananthapuram","london_traffic","snow_at_verdi_square","roll-waves_rain_street","cars_passing_by_at_night","snowfall_in_pangi_valley","snowy_day_in_dallas")
PREVIOUS_CREATORS={"beck","logan","stierch","baeta","anro0002","nesnad"}

def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def inspect_media(path):
    """Decode every video frame using ffmpeg; ffprobe metadata is not a frame count."""
    a=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)]))
    video=next((x for x in a["streams"] if x.get("codec_type")=="video"),None)
    if video is None:raise ValueError("no video stream")
    duration=float(a["format"]["duration"])
    if duration<3:raise ValueError("clip too short")
    completed=subprocess.run(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(path),"-map","0:v:0","-f","null","-"],capture_output=True)
    if completed.returncode!=0:raise ValueError("clip full decode failed")
    return {"duration_s":duration,"width":video["width"],"height":video["height"],"frame_rate":video["avg_frame_rate"],"codec":video["codec_name"],"codec_full_decode":"ffmpeg -xerror passed","sha256":hash_file(path)}

def label(c):
    return CLASSES[c["condition"]]

def group_gate(clips):
    counts={}
    failures=[]
    for role in ("train","evaluation"):
        counts[role]={}
        for cls in ("snow","no_snow"):
            rows=[x for x in clips if x["role"]==role and label(x)==cls]
            groups=len({x["group"] for x in rows})
            counts[role][cls]={"clips":len(rows),"groups":groups}
            if groups<3:failures.append(f"{role} {cls}: {groups} independent groups < 3")
    ev=[x for x in clips if x["role"]=="evaluation"]
    road=lambda c:c["scene"]=="road"
    if not any(road(x) and label(x)=="snow" for x in ev):failures.append("evaluation missing road-facing snow")
    for condition in ("rain","ground_snow","night_clear"):
        if not any(x["condition"]==condition and (condition!="night_clear" or road(x)) for x in ev):failures.append("evaluation missing "+condition)
    for cls in ("snow","no_snow"):
        if not any(label(x)==cls and x["camera_motion"]=="fixed" for x in ev):failures.append("evaluation missing fixed-camera "+cls)
    return {"pass":not failures,"counts":counts,"failures":failures}

def validate(doc,media=None):
    seen=set(); ids=set(); bindings={}
    for c in doc["clips"]:
        if any(not isinstance(c.get(k),str) or not c[k] for k in REQUIRED):raise ValueError("missing fields: "+str(c.get("id")))
        if c["role"] not in {"train","evaluation","excluded"}:raise ValueError("invalid role")
        if c["id"] in ids:raise ValueError("duplicate id")
        ids.add(c["id"])
        if not re.fullmatch("[0-9a-f]{64}",c["sha256"]):raise ValueError("invalid hash")
        if c["sha256"] in seen:raise ValueError("duplicate media hash")
        seen.add(c["sha256"])
        if c["role"]=="excluded":continue
        if c["condition"] not in CLASSES:raise ValueError("unknown label in active role")
        if c["license"] not in LICENSES or not all(c[k].startswith("https://") for k in ["source_url","download_url"]):raise ValueError("missing eligible rights/source")
        if c["motion_type"]!="real_time":raise ValueError("non-real-time footage")
        if c["sha256"] in OLD_HASHES or any(k in c["source_url"].lower() for k in OLD_SOURCES):raise ValueError("old benchmark excluded")
        if c["role"]=="evaluation" and (c["id"] in PILOT_IDS or c["creator_key"].lower() in PREVIOUS_CREATORS):raise ValueError("prior pilot group cannot be external")
        for k in ("creator_key","camera_key","event_key","source_url","group"):
            v=c[k].strip().lower()
            if v in {"unknown","unspecified","n/a"}:raise ValueError("unresolved group identity")
            key=(k,v)
            if key in bindings and bindings[key]!=(c["role"],c["group"]):raise ValueError("related clips assigned to different groups/splits: "+str(key))
            bindings[key]=(c["role"],c["group"])
        if media is not None:
            p=(Path(media)/c["path"]).resolve()
            if hash_file(p)!=c["sha256"]:raise ValueError("media changed: "+c["id"])
    active=[c for c in doc["clips"] if c["role"]!="excluded"]
    return group_gate(active)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("--media",type=Path)
    p.add_argument("--decode",action="store_true",help="full decode every active clip")
    a=p.parse_args()
    doc=json.loads(a.catalog.read_text())
    gate=validate(doc,a.media)
    if a.decode:
        if a.media is None:p.error("--decode needs --media")
        gate["decodes"]={c["id"]:inspect_media(a.media/c["path"]) for c in doc["clips"] if c["role"]!="excluded"}
    print(json.dumps(gate,indent=2))
    raise SystemExit(0 if gate["pass"] else 2)
if __name__=="__main__":main()
