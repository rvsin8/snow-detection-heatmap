import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import cv2
import numpy as np

from liveops.config import load_config
from liveops.state import CameraState,parse_frame
from liveops.supervisor import CaptureSupervisor

POLICY=json.loads((Path(__file__).resolve().parents[1]/"product"/"ops-policy.json").read_text())

def packet():
    img=np.full((160,160,3),90,np.uint8);ok,enc=cv2.imencode(".jpg",img);assert ok
    b=enc.tobytes()
    return {"type":"frame","jpeg_b64":base64.b64encode(b).decode(),"jpeg_sha256":hashlib.sha256(b).hexdigest(),
            "processed_frame_sha256":hashlib.sha256(img.tobytes()).hexdigest(),"size":[160,160],"valid":True,
            "proxy_pct":.1,"source_pts_s":0,"measurement_reason":"QA synthetic","visibility_status":"Unknown"}

class SupervisorFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();p=Path(self.tmp.name)/"config.json"
        p.write_text(json.dumps({"schema_version":1,"review_policy_path":str(Path(__file__).resolve().parents[1]/"product/ops-policy.json"),"cameras":[{"id":"test","kind":"file","path":"not-opened.avi"}],
            "connect_timeout_s":.55,"frame_timeout_s":.6,"stale_after_s":.3,"retention_s":10,"retain_incident_previews":True}))
        self.settings=load_config(p);self.state=CameraState(self.settings.cameras[0],self.settings,POLICY)
    def tearDown(self):self.tmp.cleanup()
    def run_fake(self,script):
        su=CaptureSupervisor(self.state,threading.Event());proc=subprocess.Popen([sys.executable,"-c",script],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
        su._spawn=lambda:proc
        start=time.monotonic();eof,got,reason=su._session();elapsed=time.monotonic()-start
        self.assertIsNotNone(proc.poll());self.assertLess(elapsed,3)
        return eof,got,reason
    def test_hung_open_is_terminated(self):
        eof,got,reason=self.run_fake("import time;time.sleep(60)")
        self.assertFalse(eof);self.assertFalse(got);self.assertIn("timeout",reason)
    def test_hung_read_after_frame_is_terminated(self):
        msg=json.dumps(packet())
        script="import time;print('{\"type\":\"opened\"}',flush=True);print("+repr(msg)+",flush=True);time.sleep(60)"
        eof,got,reason=self.run_fake(script)
        self.assertFalse(eof);self.assertTrue(got);self.assertEqual(reason,"Capture frame timeout")
    def test_preview_retention_cap_and_ttl(self):
        b,meta=parse_frame(packet(),640);self.state.opened()
        for i in range(20):
            self.state.received(b,meta);self.state.checkpoint("Synthetic checkpoint")
        self.assertLessEqual(len(self.state.incident_previews),16)
        self.assertLessEqual(sum(len(r["jpeg"]) for r in self.state.incident_previews.values()),8*1024*1024)
        self.assertEqual(self.state.frames_received,20)
        with self.state.lock:self.state._sync_previews(time.monotonic()+11)
        self.assertEqual(len(self.state.incident_previews),0)
    def test_latest_preview_sequence_refusal(self):
        b,meta=parse_frame(packet(),640);self.state.opened();self.state.received(b,meta);self.state.received(b,meta)
        with self.assertRaisesRegex(ValueError,"advanced"):self.state.preview(1)
        self.assertEqual(self.state.preview(2)[3],2)

if __name__=="__main__":unittest.main()
