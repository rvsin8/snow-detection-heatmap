"""Actual loopback HTTP integration and deterministic disconnect/reconnect."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen,Request
from urllib.error import HTTPError

from liveops.config import load_config
from liveops.fixture import make
from liveops.state import Queue,CameraState,parse_frame,review_decision

ROOT=Path(__file__).resolve().parent.parent
POLICY=json.loads((ROOT/"product/ops-policy.json").read_text())

def request(url,path,method="GET",body=None,headers=None):
    h=dict(headers or {})
    data=None
    if body is not None:data=json.dumps(body).encode();h["Content-Type"]="application/json"
    with urlopen(Request(url+path,data=data,method=method,headers=h),timeout=5) as r:
        return r.status,r.headers,r.read()

def json_get(url,path="/api/status"):
    return json.loads(request(url,path)[2])

def wait_for(fn,timeout=14):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        value=fn()
        if value:return value
        time.sleep(.08)
    raise AssertionError("timed out waiting for local service")

class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.dir=Path(self.temp.name);self.path=self.dir/"config.json"
    def tearDown(self):self.temp.cleanup()
    def load(self,camera,**fields):
        self.path.write_text(json.dumps({"schema_version":1,"review_policy_path":str(ROOT/"product/ops-policy.json"),"cameras":[camera],**fields}))
        return load_config(self.path)
    def test_private_rtsp_environment_source_never_repr(self):
        c={"id":"authorized","kind":"rtsp","url_env":"SNOWFIELD_QA_RTSP"}
        os.environ["SNOWFIELD_QA_RTSP"]="rtsp://qa-user:qa-secret@127.0.0.1/never-connected"
        try:
            settings=self.load(c) # source validation only, never connect
            self.assertNotIn("qa-secret",repr(settings));self.assertEqual(settings.cameras[0].kind,"rtsp")
        finally:os.environ.pop("SNOWFIELD_QA_RTSP",None)
    def test_literal_url_refused(self):
        with self.assertRaises(ValueError):self.load({"id":"x","kind":"rtsp","path":"rtsp://example.invalid"})
        with self.assertRaises(ValueError):self.load({"id":"x","kind":"file","path":"http://example.invalid"})
    def test_device_explicit_no_scan(self):
        c=self.load({"id":"x","kind":"device","device_index":0})
        self.assertEqual(c.cameras[0].source,0)
        with self.assertRaises(ValueError):self.load({"id":"x","kind":"device"})
    def test_review_policy_explicit_and_configurable(self):
        from liveops.server import review_policy
        p=self.dir/"custom-policy.json"
        p.write_text(json.dumps({"schema_version":1,"policy_id":"custom-qa","activity_on_pct":1.2,"activity_off_pct":.4,"activity_on_s":4,"activity_off_s":5,"coverage_gap_s":2}))
        c=self.load({"id":"x","kind":"file","path":"not-opened.avi"},review_policy_path=str(p))
        policy,digest=review_policy(c.review_policy_path)
        self.assertEqual(policy["activity_on_pct"],1.2);self.assertEqual(digest,hashlib.sha256(p.read_bytes()).hexdigest())
        self.path.write_text(json.dumps({"schema_version":1,"cameras":[{"id":"x","kind":"file","path":"not-opened.avi"}]}))
        with self.assertRaisesRegex(ValueError,"review_policy_path"):load_config(self.path)
        p.write_text('{"schema_version":1,"policy_id":"bad","activity_on_pct":0,"activity_off_pct":1,"activity_on_s":1,"activity_off_s":1,"coverage_gap_s":1}')
        with self.assertRaises(ValueError):review_policy(p)
    def test_unknown_before_any_real_frame(self):
        c=self.load({"id":"x","kind":"file","path":"not-opened.avi"})
        state=CameraState(c.cameras[0],c,POLICY);snapshot=state.status()
        self.assertEqual(snapshot["health"],"unknown");self.assertIsNone(snapshot["measurement"]);self.assertIsNone(snapshot["last_seen_utc"]);self.assertIsNone(state.preview())
    def test_bounds(self):
        with self.assertRaises(ValueError):self.load({"id":"x","kind":"file","path":"x","capture_fps":60})
        with self.assertRaises(ValueError):self.load({"id":"x","kind":"file","path":"x"},stale_after_s=5,frame_timeout_s=1)

class QueueTests(unittest.TestCase):
    def test_hysteresis_and_gap_dedup(self):
        q=Queue(POLICY,10,10);u="2026-01-01T00:00:00Z";e={"frame_sequence":1,"generation":1}
        for n in range(5):q.observation(n*.5,u,.4,e,1)
        self.assertEqual(len(q.items),1);self.assertEqual(q.items[0]["kind"],"visual-activity")
        for n in range(3):q.unavailable(2.1+n*.6,u,"missing",e)
        self.assertEqual([i["kind"] for i in q.items],["visual-activity","evidence-gap"])
        self.assertIsNotNone(q.items[0]["closed_at_utc"])
        q.observation(4.0,u,.2,e,1);self.assertIsNotNone(q.items[1]["closed_at_utc"])
    def test_distant_high_samples_never_continuous(self):
        q=Queue(POLICY,10,10)
        q.observation(1,"a",.4,{},1);q.observation(10,"b",.4,{},1)
        self.assertEqual(q.items,[])
    def test_closed_retention_and_count_bounds(self):
        q=Queue(POLICY,10,10)
        for i in range(15):
            q.manual(i/10,"x",{"generation":1,"frame_sequence":i,"received_at_utc":"x"},"QA")
        self.assertEqual(len(q.items),10);self.assertEqual(q.dropped,5)
        q.prune(20);self.assertEqual(len(q.items),0)
    def test_review_requires_note(self):
        with self.assertRaises(ValueError):review_decision("reviewed-no-action","","")
    def test_bad_preview_rejected(self):
        with self.assertRaises(ValueError):parse_frame({"type":"frame","jpeg_b64":"bad"},640)

class LiveIntegration(unittest.TestCase):
    def test_real_entrypoint_capture_disconnect_reconnect_review_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);video=make(root/"camera.avi",seconds=2,fps=12);hidden=root/"camera-off.avi"
            config=root/"config.json";config.write_text(json.dumps({"schema_version":1,"review_policy_path":str(ROOT/"product/ops-policy.json"),
                "cameras":[{"id":"fixture","kind":"file","path":str(video),"loop":True,"fixed_camera":True,"capture_fps":5,"site_alias":"QA site","camera_alias":"Synthetic camera"}],
                "stale_after_s":.4,"frame_timeout_s":1.2,"connect_timeout_s":5,
                "reconnect_min_s":.15,"reconnect_max_s":.3,"max_incidents":10,"retention_s":10,"retain_incident_previews":True}))
            proc=subprocess.Popen([sys.executable,"-m","liveops.server","--config",str(config),"--port","0"],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                sel=selectors.DefaultSelector();sel.register(proc.stdout,selectors.EVENT_READ)
                self.assertTrue(sel.select(8),"server did not start");line=proc.stdout.readline();sel.close()
                info=json.loads(line);self.assertEqual(info["scope"],"loopback-only");url=info["url"].rstrip("/")
                self.assertTrue(url.startswith("http://127.0.0.1:"))
                for path,marker in [("/",b"Snowfield"),("/app.js",b"/api/status"),("/style.css",b".camera-btn")]:
                    code,_,body=request(url,path);self.assertEqual(code,200);self.assertIn(marker,body)
                def cam():
                    data=json_get(url);return data,data["cameras"][0]
                def current():
                    data,c=cam();return (data,c) if c["health"]=="current" and c["measurement"] and c["frames_received"]>=2 else None
                first,c=wait_for(current)
                self.assertTrue(c["preview_available"]);self.assertGreaterEqual(c["successful_opens"],1)
                code,h,jpeg=request(url,"/api/frame/fixture")
                self.assertEqual(code,200);self.assertEqual(hashlib.sha256(jpeg).hexdigest(),h["X-Preview-SHA256"])
                self.assertLessEqual(len(jpeg),512*1024);self.assertEqual(first["retention"]["latest_preview_count_per_camera"],1)
                # Rename while decoder has the original file open. On EOF, the
                # next explicit reopen fails until we restore the exact path.
                video.rename(hidden)
                def stale():
                    data,c=cam();return (data,c) if c["health"]=="stale" and c["source_status"]=="reconnecting" and c["capture_attempts"]>first["cameras"][0]["capture_attempts"] and c["successful_opens"]==first["cameras"][0]["successful_opens"] and c["source_message"]=="Capture backend unavailable" and any(i["kind"]=="evidence-gap" for i in c["incidents"]) else None
                after,c=wait_for(stale)
                self.assertIsNone(c["measurement"]);self.assertIsNotNone(c["last_seen_utc"])
                _,stale_header,_=request(url,"/api/frame/fixture")
                self.assertEqual(stale_header["X-Evidence-Health"],"stale")
                video_restored=hidden.rename(video)
                def recovered():
                    data,r=cam();return (data,r) if r["health"]=="current" and r["successful_opens"]>c["successful_opens"] else None
                recovered_data,r=wait_for(recovered)
                self.assertGreater(r["capture_attempts"],first["cameras"][0]["capture_attempts"])
                # Unauthorized cross-origin review refused. Actual current-frame
                # checkpoint then explicit reviewed state with local token.
                with self.assertRaises(HTTPError) as exc:request(url,"/api/checkpoint","POST",{"camera_id":"fixture","note":"QA"},{"Origin":"https://example.invalid","X-Snowfield-CSRF":recovered_data["csrf"]})
                self.assertEqual(exc.exception.code,403)
                with self.assertRaises(HTTPError) as exc:request(url,"/api/status",headers={"Host":"example.invalid"})
                self.assertEqual(exc.exception.code,403)
                headers={"Origin":url,"X-Snowfield-CSRF":recovered_data["csrf"]}
                def checkpoint():
                    try:return json.loads(request(url,"/api/checkpoint","POST",{"camera_id":"fixture","note":"Synthetic QA inspection only"},headers)[2])["incident"]
                    except HTTPError as e:
                        if e.code==400:return None
                        raise
                item=wait_for(checkpoint);self.assertEqual(item["kind"],"manual-checkpoint")
                self.assertTrue(item["preview_available"])
                _,hdr,retained=request(url,"/api/incident-frame/fixture/"+item["id"])
                self.assertEqual(hashlib.sha256(retained).hexdigest(),hdr["X-Preview-SHA256"])
                saved=json.loads(request(url,"/api/review","POST",{"camera_id":"fixture","incident_id":item["id"],"state":"camera-or-data-issue","note":"QA test decision, not actual operator","reviewer":"QA"},headers)[2])
                self.assertEqual(saved["incident"]["review"]["state"],"camera-or-data-issue")
                ui=subprocess.run(["node",str(ROOT/"liveops"/"test_ui.cjs"),url],capture_output=True,text=True,timeout=20)
                self.assertEqual(ui.returncode,0,ui.stderr);self.assertIn("Actual served UI controller",ui.stdout)
                packet=json_get(url,"/api/export")
                self.assertNotIn("csrf",packet);self.assertNotIn(str(root),json.dumps(packet))
                self.assertEqual(packet["packet_type"],"snowfield-live-operator-review")
                self.assertTrue(any(i["id"]==item["id"] for i in packet["cameras"][0]["incidents"]))
                self.assertLessEqual(packet["cameras"][0]["retained_incident_previews"],16)
                print(json.dumps({"qa":"actual local service synthetic fixture","initial_frames":first["cameras"][0]["frames_received"],"stale_measurement":c["measurement"],"missing_file_failed_attempt":c["capture_attempts"],"missing_file_successful_opens":c["successful_opens"],"recovered_opens":r["successful_opens"],"recovered_attempts":r["capture_attempts"],"manual_review":saved["incident"]["review"]["state"],"retained_preview_hash_verified":True,"scope":info["scope"]}))
            finally:
                proc.terminate()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                stderr=proc.stderr.read();proc.stdout.close();proc.stderr.close()
                self.assertNotIn(str(root),stderr)

if __name__=="__main__":unittest.main()
