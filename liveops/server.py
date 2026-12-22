"""Loopback-only local Snowfield review service."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import secrets
import signal
import threading
from urllib.parse import urlsplit,parse_qs

from .config import load_config
from .state import CameraState,utcnow
from .supervisor import Fleet

ROOT=Path(__file__).resolve().parent.parent
ASSETS=Path(__file__).resolve().parent
MAX_POST=16*1024

class ReviewServer(ThreadingHTTPServer):
    daemon_threads=True
    request_queue_size=16
    def __init__(self,port,fleet,settings,policy,policy_digest):
        super().__init__(("127.0.0.1",port),Handler)
        self.fleet=fleet;self.settings=settings;self.policy=policy;self.policy_digest=policy_digest
        self.csrf=secrets.token_urlsafe(32)
        self.allowed_hosts={f"127.0.0.1:{self.server_port}",f"localhost:{self.server_port}"}
        self.allowed_origins={"http://"+h for h in self.allowed_hosts}
    def snapshot(self):
        return {"schema_version":1,"generated_at_utc":utcnow(),"service_scope":"Loopback local single-operator review service; no remote auth or automatic dispatch",
                "disclaimer":"Unsigned image activity and observation availability only. Receipt times are local, not verified capture UTC. No certified weather, safety, service-completion or legal evidence claim.",
                "policy":self.policy,"policy_sha256":self.policy_digest,
                "retention":{"per_camera_incidents":self.settings.max_incidents,"closed_incident_and_preview_retention_s":self.settings.retention_s,
                    "retain_incident_previews":self.settings.retain_incident_previews,"per_camera_incident_preview_limit":16,
                    "per_camera_incident_preview_bytes_limit":8*1024*1024,"latest_preview_count_per_camera":1},
                "cameras":[s.status() for s in self.fleet.states.values()]}

class Handler(BaseHTTPRequestHandler):
    server_version="SnowfieldLocal/1"
    sys_version=""
    timeout=5
    def log_message(self,*args):pass # Never log source URL, request notes or secrets.
    def _response(self,status,data,content_type,extra=None):
        self.send_response(status)
        self.send_header("Content-Type",content_type);self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        for k,v in (extra or {}).items():self.send_header(k,str(v))
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def _json(self,status,data,extra=None):
        self._response(status,json.dumps(data,allow_nan=False,separators=(",",":")).encode(),"application/json; charset=utf-8",extra)
    def _error(self,status,text):self._json(status,{"error":text})
    def _host(self):
        if self.headers.get("Host","") not in self.server.allowed_hosts:
            self._error(403,"Loopback host required");return False
        return True
    def do_GET(self):
        if not self._host():return
        parts=urlsplit(self.path);path=parts.path
        if path in ("/","/app.js","/style.css"):
            name={"/":"index.html","/app.js":"app.js","/style.css":"style.css"}[path]
            mime={"/":"text/html; charset=utf-8","/app.js":"application/javascript; charset=utf-8","/style.css":"text/css; charset=utf-8"}[path]
            self._response(200,(ASSETS/name).read_bytes(),mime);return
        if path=="/api/status":
            self._json(200,{**self.server.snapshot(),"csrf":self.server.csrf});return
        if path=="/api/export":
            self._json(200,{"packet_type":"snowfield-live-operator-review",**self.server.snapshot()},
                       {"Content-Disposition":'attachment; filename="snowfield-live-review.json"'});return
        if path.startswith("/api/frame/"):
            identity=path.removeprefix("/api/frame/");s=self.server.fleet.states.get(identity)
            if s is None:self._error(404,"Camera not configured");return
            try:
                query=parse_qs(parts.query);seq=int(query["sequence"][0]) if "sequence" in query else None
                preview=s.preview(seq)
            except (ValueError,IndexError):self._error(409,"Preview advanced or invalid sequence");return
            if preview is None:self._error(404,"No decoded preview");return
            data,sha,health,seq=preview
            self._response(200,data,"image/jpeg",{"X-Preview-SHA256":sha,"X-Frame-Sequence":seq,"X-Evidence-Health":health});return
        if path.startswith("/api/incident-frame/"):
            tail=path.removeprefix("/api/incident-frame/").split("/")
            if len(tail)!=2 or tail[0] not in self.server.fleet.states:self._error(404,"Preview not retained");return
            preview=self.server.fleet.states[tail[0]].incident_preview(tail[1])
            if preview is None:self._error(404,"Incident preview not retained");return
            data,ref=preview
            self._response(200,data,"image/jpeg",{"X-Preview-SHA256":ref["jpeg_sha256"],"X-Frame-Sequence":ref["frame_sequence"],"X-Evidence-Health":ref["health_at_attachment"]});return
        self._error(404,"Not found")
    def do_POST(self):
        if not self._host():return
        token=self.headers.get("X-Snowfield-CSRF","")
        if self.headers.get("Origin") not in self.server.allowed_origins or not token.isascii() or not secrets.compare_digest(token,self.server.csrf):
            self._error(403,"Same-origin local review token required");return
        if self.headers.get("Content-Type","").split(";",1)[0]!="application/json":
            self._error(415,"JSON required");return
        try:length=int(self.headers.get("Content-Length","0"))
        except ValueError:length=-1
        if not 1<=length<=MAX_POST:self._error(413,"Invalid review request size");return
        try:
            self.connection.settimeout(3)
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict):raise ValueError("invalid body")
            identity=body.get("camera_id");s=self.server.fleet.states.get(identity)
            if s is None:self._error(404,"Camera not configured");return
            path=urlsplit(self.path).path
            if path=="/api/checkpoint":
                if set(body)!={"camera_id","note"}:raise ValueError("invalid checkpoint fields")
                item=s.checkpoint(body["note"])
            elif path=="/api/review":
                if set(body)!={"camera_id","incident_id","state","note","reviewer"}:raise ValueError("invalid review fields")
                item=s.review(body["incident_id"],body["state"],body["note"],body["reviewer"])
            else:self._error(404,"Not found");return
            self._json(200,{"incident":item})
        except KeyError:self._error(404,"Incident not retained")
        except (ValueError,TypeError,OSError):self._error(400,"Review refused: check current frame, required note and fields")

def review_policy(path):
    raw=path.read_bytes()
    if len(raw)>16384:raise ValueError("review policy exceeds local bound")
    policy=json.loads(raw)
    if not isinstance(policy,dict) or policy.get("schema_version")!=1 or not isinstance(policy.get("policy_id"),str) or not 1<=len(policy["policy_id"])<=120:
        raise ValueError("invalid operator review policy")
    from .state import finite
    allowed={"schema_version","policy_id","activity_on_pct","activity_off_pct","activity_on_s","activity_off_s","coverage_gap_s","maximum_adjacent_nominal_frames","minimum_gap_detection_s","scope"}
    if set(policy)-allowed:raise ValueError("unknown review policy field")
    required=("activity_on_pct","activity_off_pct","activity_on_s","activity_off_s","coverage_gap_s")
    if any(not finite(policy.get(k)) for k in required):raise ValueError("review thresholds must be finite")
    if not 0<=policy["activity_off_pct"]<policy["activity_on_pct"]<=100:raise ValueError("invalid review hysteresis")
    if any(not .1<=policy[k]<=3600 for k in required[2:]):raise ValueError("invalid review duration")
    # Export only fields used by the live queue, not arbitrary text or offline-only settings.
    selected={"schema_version":1,"policy_id":policy["policy_id"],**{k:policy[k] for k in required}}
    return selected,hashlib.sha256(raw).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True,type=Path);p.add_argument("--port",type=int,default=8765)
    a=p.parse_args()
    try:
        if not 0<=a.port<=65535:raise ValueError()
        settings=load_config(a.config)
        policy,digest=review_policy(settings.review_policy_path)
        fleet=Fleet([CameraState(c,settings,policy) for c in settings.cameras]);server=ReviewServer(a.port,fleet,settings,policy,digest)
    except (ValueError,OSError,TypeError):
        p.exit(2,"Snowfield configuration or local bind refused. Check authorized source settings and port; credentials are not logged.\n")
    def stop(*_):threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    fleet.start();print(json.dumps({"status":"ready","url":f"http://127.0.0.1:{server.server_port}/","scope":"loopback-only"}),flush=True)
    try:server.serve_forever(poll_interval=.2)
    finally:fleet.close();server.server_close()
if __name__=="__main__":main()
