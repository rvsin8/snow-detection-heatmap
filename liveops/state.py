"""Thread-safe bounded evidence state and human review queue."""
from datetime import datetime,timezone
from collections import OrderedDict
import base64
import hashlib
import math
import re
import threading
import time
import uuid

HEX=re.compile(r"^[0-9a-f]{64}$")
MAX_JPEG=512*1024
REVIEW_STATES={"needs-inspection","non-weather-motion","camera-or-data-issue","reviewed-no-action","potential-weather-manual-check"}

def utcnow():return datetime.now(timezone.utc).isoformat().replace("+00:00","Z")
def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def parse_frame(message,max_edge):
    if message.get("type")!="frame":raise ValueError("not a frame")
    encoded=message.get("jpeg_b64")
    if not isinstance(encoded,str) or len(encoded)>4*((MAX_JPEG+2)//3):raise ValueError("invalid JPEG payload")
    data=base64.b64decode(encoded,validate=True)
    if not data or len(data)>MAX_JPEG or data[:2]!=b"\xff\xd8" or data[-2:]!=b"\xff\xd9":raise ValueError("invalid JPEG bytes")
    jpeg=message.get("jpeg_sha256");frame=message.get("processed_frame_sha256")
    if not isinstance(jpeg,str) or not HEX.fullmatch(jpeg) or hashlib.sha256(data).hexdigest()!=jpeg:raise ValueError("JPEG digest mismatch")
    if not isinstance(frame,str) or not HEX.fullmatch(frame):raise ValueError("invalid processed frame digest")
    size=message.get("size")
    if not isinstance(size,list) or len(size)!=2 or not all(isinstance(v,int) and not isinstance(v,bool) and 1<=v<=max_edge for v in size):raise ValueError("invalid dimensions")
    value=message.get("proxy_pct")
    valid=message.get("valid") is True and finite(value) and 0<=value<=100
    pts=message.get("source_pts_s")
    if pts is not None and (not finite(pts) or pts<0):pts=None
    return data,{"jpeg_sha256":jpeg,"processed_frame_sha256":frame,"size":size,"source_pts_s":pts,
        "valid":valid,"proxy_pct":float(value) if valid else None,
        "measurement_reason":str(message.get("measurement_reason","Measurement unavailable"))[:180],
        "visibility_status":"Unknown: no surveyed landmark calibration in live MVP"}

def review_decision(state,note,reviewer):
    if state not in REVIEW_STATES or not isinstance(note,str) or len(note)>2000 or not isinstance(reviewer,str) or len(reviewer)>120:
        raise ValueError("invalid operator decision")
    if state!="needs-inspection" and not note.strip():raise ValueError("review note required")
    return {"state":state,"note":note.strip(),"reviewer":reviewer.strip(),"reviewed_at_utc":utcnow()}

class Queue:
    """The frozen offline review policy applied to actual new observations only."""
    def __init__(self,policy,maximum,retention):
        self.policy=policy;self.maximum=maximum;self.retention=retention
        self.items=[];self.dropped=0
        self.high=None;self.low=None;self.visual=None;self.gap_start=None;self.gap=None
        self.last_valid_at=None
    def _add(self,kind,now,utc,started,reason,evidence=None,open=True):
        item={"id":uuid.uuid4().hex,"kind":kind,"started_at_utc":started,"created_at_utc":utc,"reason":reason,
              "evidence":dict(evidence) if evidence else None,"closed_at_utc":None,"close_reason":None,
              "review":{"state":"needs-inspection","note":"","reviewer":"","reviewed_at_utc":None},
              "_closed_mono":None}
        if not open:item.update(closed_at_utc=utc,close_reason="Manual current-frame checkpoint",_closed_mono=now)
        self.items.append(item);self.prune(now);return item
    def _close(self,item,now,utc,reason):
        if item is not None:item.update(closed_at_utc=utc,close_reason=reason,_closed_mono=now)
    def prune(self,now):
        original=len(self.items)
        self.items=[i for i in self.items if i["_closed_mono"] is None or now-i["_closed_mono"]<=self.retention]
        self.dropped+=original-len(self.items)
        while len(self.items)>self.maximum:
            index=next((i for i,item in enumerate(self.items) if item["_closed_mono"] is not None),None)
            if index is None:break # at most two open automatic cues per camera
            self.items.pop(index);self.dropped+=1
    def _break_visual(self,now,utc,reason):
        self._close(self.visual,now,utc,reason);self.visual=None;self.high=None;self.low=None
        self.last_valid_at=None
    def unavailable(self,now,utc,reason,evidence=None):
        self._break_visual(now,utc,"Measurement unavailable; no continuity assumed")
        if self.gap_start is None:self.gap_start=(now,utc,reason,evidence)
        if self.gap is None and now-self.gap_start[0]>=self.policy["coverage_gap_s"]:
            _,start,why,ev=self.gap_start;self.gap=self._add("evidence-gap",now,utc,start,why,ev)
        self.prune(now)
    def observation(self,now,utc,value,evidence,max_adjacent):
        # If no new valid frames have arrived within the freshness bound, do
        # not turn two distant high readings into a sustained activity cue.
        if self.last_valid_at is not None and now-self.last_valid_at>max_adjacent:
            self._break_visual(now,utc,"Observation interval exceeded continuity bound")
        self.last_valid_at=now
        self._close(self.gap,now,utc,"New valid image measurement received")
        self.gap=None;self.gap_start=None
        if self.visual is None:
            if value>=self.policy["activity_on_pct"]:
                if self.high is None:self.high=(now,utc,evidence)
                if now-self.high[0]>=self.policy["activity_on_s"]:
                    _,start,ev=self.high
                    self.visual=self._add("visual-activity",now,utc,start,"Sustained image activity; inspect manually",ev)
            else:self.high=None
        elif value<=self.policy["activity_off_pct"]:
            if self.low is None:self.low=(now,utc)
            if now-self.low[0]>=self.policy["activity_off_s"]:
                self._close(self.visual,now,utc,"Sustained return below review threshold")
                self.visual=None;self.high=None;self.low=None
        else:self.low=None
        self.prune(now)
    def intentional_end(self,now,utc):
        self._break_visual(now,utc,"Recording intentionally ended")
        self._close(self.gap,now,utc,"Recording intentionally ended");self.gap=None;self.gap_start=None
        self.prune(now)
    def manual(self,now,utc,evidence,note):
        if not isinstance(note,str) or not note.strip() or len(note)>2000:raise ValueError("manual checkpoint note required")
        if any(i["kind"]=="manual-checkpoint" and i["evidence"] and i["evidence"].get("generation")==evidence["generation"] and
               i["evidence"].get("frame_sequence")==evidence["frame_sequence"] for i in self.items):
            raise ValueError("manual checkpoint already exists for this retained frame")
        return self._add("manual-checkpoint",now,utc,evidence["received_at_utc"],"Operator checkpoint: "+note.strip(),evidence,open=False)
    def review(self,incident_id,state,note,reviewer):
        i=next((x for x in self.items if x["id"]==incident_id),None)
        if i is None:raise KeyError("incident not retained")
        i["review"]=review_decision(state,note,reviewer)
        return self.public_item(i)
    @staticmethod
    def public_item(item):return {k:v for k,v in item.items() if not k.startswith("_")}
    def public(self):return [self.public_item(i) for i in self.items]

class CameraState:
    def __init__(self,camera,settings,policy):
        self.camera=camera;self.settings=settings;self.lock=threading.RLock()
        self.queue=Queue(policy,settings.max_incidents,settings.retention_s)
        self.source_status="connecting";self.reason="Waiting for first frame";self.attempts=0;self.generation=0
        self.frames_received=0;self.last_seen_mono=None;self.last_seen_utc=None;self.last_meta=None;self.jpeg=None
        self.created=time.monotonic();self.incident_previews=OrderedDict();self._known_incident_ids=set();self.dropped_previews=0
    def _sync_previews(self,now):
        retained={i["id"] for i in self.queue.items}
        for identity,record in list(self.incident_previews.items()):
            if identity not in retained or now-record["created_mono"]>self.settings.retention_s:
                self.incident_previews.pop(identity,None);self.dropped_previews+=1
        if self.settings.retain_incident_previews and self.jpeg is not None:
            for i in self.queue.items:
                if i["id"] in self._known_incident_ids:continue
                ref={"jpeg_sha256":self.last_meta["jpeg_sha256"],"frame_sequence":self.last_meta["frame_sequence"],
                     "received_at_utc":self.last_meta["received_at_utc"],"health_at_attachment":self.health(now),
                     "note":"Preview attached at cue creation; may be last available frame, not exact cue start"}
                self.incident_previews[i["id"]]={"jpeg":self.jpeg,"ref":ref,"created_mono":now}
                i["preview_reference"]=ref
        self._known_incident_ids=retained
        while len(self.incident_previews)>16 or sum(len(r["jpeg"]) for r in self.incident_previews.values())>8*1024*1024:
            self.incident_previews.popitem(last=False);self.dropped_previews+=1
    def source(self,status,reason):
        with self.lock:
            self.source_status=status;self.reason=reason
            if status in ("ended","stopped"):self.queue.intentional_end(time.monotonic(),utcnow())
            elif status!="streaming":self.queue.unavailable(time.monotonic(),utcnow(),reason,self.last_meta)
            self._sync_previews(time.monotonic())
    def begin_attempt(self):
        with self.lock:
            self.attempts+=1;self.source_status="connecting" if self.attempts==1 else "reconnecting"
            self.reason="Opening authorized source" if self.attempts==1 else "Reopening authorized source"
            self.queue.unavailable(time.monotonic(),utcnow(),self.reason,self.last_meta)
            self._sync_previews(time.monotonic())
    def opened(self):
        with self.lock:self.generation+=1;self.reason="Source opened; awaiting decoded frame"
    def received(self,jpeg,meta):
        now=time.monotonic();utc=utcnow()
        with self.lock:
            self.frames_received+=1;self.last_seen_mono=now;self.last_seen_utc=utc;self.jpeg=jpeg
            self.last_meta={**meta,"received_at_utc":utc,"generation":self.generation,"frame_sequence":self.frames_received}
            self.source_status="streaming";self.reason="Frame received"
            if meta["valid"]:self.queue.observation(now,utc,meta["proxy_pct"],self.last_meta,self.settings.stale_after_s)
            else:self.queue.unavailable(now,utc,meta["measurement_reason"],self.last_meta)
            self._sync_previews(now)
    def health(self,now):
        if self.last_seen_mono is None:return "unknown"
        return "current" if self.source_status=="streaming" and now-self.last_seen_mono<=self.settings.stale_after_s else "stale"
    def tick(self):
        now=time.monotonic();utc=utcnow()
        with self.lock:
            h=self.health(now)
            if self.source_status in ("ended","stopped"):self.queue.prune(now);self._sync_previews(now);return
            if h!="current":self.queue.unavailable(now,utc,"No current frame: "+self.source_status,self.last_meta)
            elif not self.last_meta["valid"]:self.queue.unavailable(now,utc,self.last_meta["measurement_reason"],self.last_meta)
            self.queue.prune(now);self._sync_previews(now)
    def status(self):
        self.tick()
        with self.lock:
            now=time.monotonic();h=self.health(now);age=now-self.last_seen_mono if self.last_seen_mono is not None else None
            # Never expose camera path or source URL. Old measurements are not current.
            return {"id":self.camera.identity,"site_alias":self.camera.site_alias,"camera_alias":self.camera.camera_alias,
                "source_kind":self.camera.kind,"source_status":self.source_status,"source_message":"No recent frame; measurement withheld" if h=="stale" and self.source_status=="streaming" else self.reason,
                "health":h,"last_seen_utc":self.last_seen_utc,"last_seen_age_s":round(age,3) if age is not None else None,
                "capture_attempts":self.attempts,"successful_opens":self.generation,"frames_received":self.frames_received,
                "measurement":self.last_meta if h=="current" else None,
                "last_frame_reference":self.last_meta,"preview_available":self.jpeg is not None,
                "preview_retention":"Latest decoded preview plus optional bounded incident previews, in memory",
                "incident_preview_retention_enabled":self.settings.retain_incident_previews,
                "retained_incident_previews":len(self.incident_previews),"expired_or_evicted_previews":self.dropped_previews,
                "incidents":[{**i,"preview_available":i["id"] in self.incident_previews} for i in self.queue.public()],
                "expired_or_evicted_incidents":self.queue.dropped}
    def preview(self,sequence=None):
        with self.lock:
            if self.jpeg is None:return None
            if sequence is not None and sequence!=self.last_meta["frame_sequence"]:raise ValueError("Preview advanced; request current sequence")
            return self.jpeg,self.last_meta["jpeg_sha256"],self.health(time.monotonic()),self.last_meta["frame_sequence"]
    def incident_preview(self,identity):
        with self.lock:
            self._sync_previews(time.monotonic());r=self.incident_previews.get(identity)
            return (r["jpeg"],r["ref"]) if r else None
    def checkpoint(self,note):
        with self.lock:
            if self.health(time.monotonic())!="current" or self.last_meta is None:raise ValueError("No current frame to reference")
            i=self.queue.manual(time.monotonic(),utcnow(),self.last_meta,note)
            self._sync_previews(time.monotonic())
            return {**self.queue.public_item(i),"preview_available":i["id"] in self.incident_previews}
    def review(self,*args):
        with self.lock:return self.queue.review(*args)
