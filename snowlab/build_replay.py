"""Embed reports locally; media remains separately hash-checked by the browser."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from .manifest import sha256
HERE=Path(__file__).resolve().parent

def utc(s):
    t=datetime.fromisoformat(s.replace("Z","+00:00"))
    if t.tzinfo is None or t.utcoffset() is None:raise ValueError("context time must have UTC offset")
    return t.timestamp()

def attach_context(data,manifest):
    if sha256(manifest)!=data["manifest_sha256"]:raise ValueError("provenance manifest hash mismatch")
    catalog={c["id"]:c for c in json.loads(Path(manifest).read_text())["clips"]}
    for result in data["results"].values():
        for c in result["clips"]:
            source=catalog[c["id"]]
            if source["sha256"]!=c["media_sha256"]:raise ValueError("manifest clip mismatch")
            c["author"]=source.get("author");c["license_url"]=source.get("license_url")
            c["context_weather"]=[]
            if not source.get("recording_start_utc") or not source.get("recording_start_source"):
                continue
            start=utc(source["recording_start_utc"])
            for observation in source.get("weather_observations",[]):
                if not all(isinstance(observation.get(k),str) and observation[k] for k in ("station","time_utc","summary","source_url")):
                    raise ValueError("incomplete weather provenance")
                c["context_weather"].append({"relative_s":utc(observation["time_utc"])-start,
                    **{k:observation[k] for k in ("station","time_utc","summary","source_url")}})

def build(report,out,manifest=None):
    data=json.loads(Path(report).read_text())
    if data.get("schema_version")!=1 or not data["results"]:raise ValueError("invalid report")
    if manifest is not None:attach_context(data,manifest)
    encoded=json.dumps(data,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=(HERE/"replay.html").read_text()
    if template.count("__REPORT__")!=1 or template.count("__LIBRARY__")!=1:raise ValueError("template markers missing or duplicate")
    Path(out).write_text(template.replace("__LIBRARY__",(HERE/"replay.js").read_text()).replace("__REPORT__",encoded))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("report",type=Path);p.add_argument("html",type=Path);p.add_argument("--manifest",type=Path);a=p.parse_args();build(a.report,a.html,a.manifest)
