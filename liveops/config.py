"""Explicit authorized sources only; no automatic discovery or credential persistence."""
from dataclasses import dataclass
import math
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

ID=re.compile(r"^[A-Za-z0-9_-]{1,40}$")
ENV=re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$")

@dataclass(frozen=True)
class Camera:
    identity:str
    site_alias:str
    camera_alias:str
    kind:str
    source:object
    loop:bool
    capture_fps:float
    max_edge:int
    fixed_camera:bool
    # Prevent accidental source string exposure in repr/logs.
    def __repr__(self):
        return f"Camera(identity={self.identity!r}, kind={self.kind!r}, source=<withheld>)"

@dataclass(frozen=True)
class Settings:
    cameras:tuple
    stale_after_s:float
    connect_timeout_s:float
    frame_timeout_s:float
    reconnect_min_s:float
    reconnect_max_s:float
    max_incidents:int
    retention_s:float
    retain_incident_previews:bool
    review_policy_path:Path

def number(value,low,high,key):
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or not low<=value<=high:
        raise ValueError("invalid setting: "+key)
    return value

def boolean(value,key):
    if not isinstance(value,bool):raise ValueError("invalid boolean: "+key)
    return value

def text_label(value,key):
    if not isinstance(value,str) or not value.strip() or len(value)>120 or any(ord(c)<32 for c in value) or "://" in value:
        raise ValueError("invalid label: "+key)
    return value.strip()

def load_config(path):
    path=Path(path).resolve()
    doc=json.loads(path.read_text())
    if not isinstance(doc,dict) or doc.get("schema_version")!=1:raise ValueError("expected configuration schema_version 1")
    allowed={"schema_version","cameras","stale_after_s","connect_timeout_s","frame_timeout_s","reconnect_min_s","reconnect_max_s","max_incidents","retention_s","retain_incident_previews","review_policy_path"}
    if set(doc)-allowed:raise ValueError("unknown configuration field")
    raw=doc.get("cameras")
    if not isinstance(raw,list) or not 1<=len(raw)<=8:raise ValueError("configure between one and eight authorized cameras")
    ids=set(); cameras=[]
    for c in raw:
        if not isinstance(c,dict):raise ValueError("camera entry must be object")
        if set(c)-{"id","site_alias","camera_alias","kind","path","device_index","url_env","loop","capture_fps","max_edge","fixed_camera"}:
            raise ValueError("unknown camera field")
        i=c.get("id")
        if not isinstance(i,str) or not ID.fullmatch(i) or i in ids:raise ValueError("invalid or duplicate camera ID")
        ids.add(i);kind=c.get("kind")
        if kind not in ("file","device","rtsp"):raise ValueError("camera kind must be file, device or rtsp")
        key={"file":"path","device":"device_index","rtsp":"url_env"}[kind]
        if any(k in c for k in {"path","device_index","url_env"}-{key}):raise ValueError("camera source fields do not match its kind")
        source=c.get(key)
        if kind=="file":
            if not isinstance(source,str) or not source or "://" in source or "\x00" in source:raise ValueError("file source must be an explicit local path")
            # Resolve relative to config; allow missing file for eventual reconnect, not directories.
            p=(path.parent/source).resolve()
            if p.exists() and not p.is_file():raise ValueError("file source must be a regular file")
            source=str(p)
        elif kind=="device":
            if isinstance(source,bool) or not isinstance(source,int) or not 0<=source<=255:raise ValueError("device_index must be explicit integer 0–255")
        else:
            if not isinstance(source,str) or not ENV.fullmatch(source):raise ValueError("RTSP source must name a private environment variable")
            # Do not echo value or parse exception text. No literal URL in JSON.
            source=os.environ.get(source,"")
            try:
                uri=urlsplit(source)
                if uri.scheme not in ("rtsp","rtsps") or not uri.hostname or not source or any(ord(x)<32 for x in source):raise ValueError()
                _=uri.port
            except Exception:raise ValueError("RTSP environment value is missing or invalid") from None
        loop=boolean(c.get("loop",False),"loop")
        if loop and kind!="file":raise ValueError("loop applies to recorded files only")
        fps=number(c.get("capture_fps",5),.5,10,"capture_fps")
        max_edge=number(c.get("max_edge",640),160,640,"max_edge")
        if not isinstance(max_edge,int):raise ValueError("max_edge must be integer")
        cameras.append(Camera(i,text_label(c.get("site_alias","Unlabeled site"),"site_alias"),text_label(c.get("camera_alias",i),"camera_alias"),
            kind,source,loop,float(fps),int(max_edge),boolean(c.get("fixed_camera",False),"fixed_camera")))
    stale=float(number(doc.get("stale_after_s",2),.3,60,"stale_after_s"))
    frame=float(number(doc.get("frame_timeout_s",5),.5,120,"frame_timeout_s"))
    if frame<stale:raise ValueError("frame_timeout_s must be at least stale_after_s")
    mn=float(number(doc.get("reconnect_min_s",.5),.1,30,"reconnect_min_s"))
    mx=float(number(doc.get("reconnect_max_s",8),.1,120,"reconnect_max_s"))
    if mx<mn:raise ValueError("reconnect_max_s must be at least reconnect_min_s")
    count=number(doc.get("max_incidents",100),10,1000,"max_incidents")
    if not isinstance(count,int):raise ValueError("max_incidents must be integer")
    raw_policy=doc.get("review_policy_path")
    if not isinstance(raw_policy,str) or not raw_policy or "://" in raw_policy:raise ValueError("explicit local review_policy_path required")
    policy_path=(path.parent/raw_policy).resolve()
    if not policy_path.is_file():raise ValueError("review policy file missing")
    return Settings(tuple(cameras),stale,float(number(doc.get("connect_timeout_s",8),.5,120,"connect_timeout_s")),
                    frame,mn,mx,count,float(number(doc.get("retention_s",3600),10,86400,"retention_s")),
                    boolean(doc.get("retain_incident_previews",False),"retain_incident_previews"),policy_path)
