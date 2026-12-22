import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import cv2
from snowlab.manifest import load_manifest,sha256
from snowlab.metrics import confusion,crossing_match,visibility_match
from snowlab.candidate import SnowProxy,LandmarkVisibility,CrossingTracker,shift_background
from snowlab.fixtures import make_fixture
from snowlab.run import run

class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.a=self.root/"a.bin";self.a.write_bytes(b"first")
        self.b=self.root/"b.bin";self.b.write_bytes(b"second")
        self.entries=[{"id":"a","storm_id":"s","split":"development","kind":"real","condition":"snow",
                       "source_url":"https://example.org/a","license":"CC BY","label_basis":"test label","path":"a.bin","sha256":sha256(self.a)},
                      {"id":"b","storm_id":"s","split":"development","kind":"real","condition":"clear",
                       "source_url":"https://example.org/b","license":"CC BY","label_basis":"test label","path":"b.bin","sha256":sha256(self.b)}]
    def tearDown(self):self.tmp.cleanup()
    def load(self):
        p=self.root/"manifest.json";p.write_text(json.dumps({"schema_version":1,"clips":self.entries}));return load_manifest(p)
    def test_valid(self):self.assertEqual(len(self.load()["clips"]),2)
    def test_storm_leakage(self):
        self.entries[1]["split"]="evaluation"
        with self.assertRaisesRegex(ValueError,"storm leakage"):self.load()
    def test_duplicate_media(self):
        self.entries[1]["sha256"]=sha256(self.a)
        with self.assertRaisesRegex(ValueError,"duplicate"):self.load()
    def test_corrupted_media(self):
        self.a.write_bytes(b"mutated")
        with self.assertRaisesRegex(ValueError,"hash-mismatched"):self.load()
    def test_synthetic_leakage(self):
        self.entries[1]["kind"]="synthetic"
        with self.assertRaisesRegex(ValueError,"synthetic"):self.load()
    def test_bogus_truth(self):
        self.entries[0]["truth"]={"crossings":[{"time_s":-1,"direction":"up"}]}
        with self.assertRaisesRegex(ValueError,"crossing"):self.load()

class TrackerTests(unittest.TestCase):
    def test_two_simultaneous_crossings(self):
        tracker=CrossingTracker(50,4,20,.5,2)
        events=[]
        for i,y in enumerate((35,43,50,57,60,53,48,52,55)):
            got,assign=tracker.update([(20,y),(80,y)],i*.1)
            events.extend(got)
        self.assertEqual([e["direction"] for e in events],["down","down"])
        self.assertEqual(len({e["track_id"] for e in events}),2)
    def test_reverse_genuine_crossing(self):
        tracker=CrossingTracker(50,4,25,.5,2)
        got=[]
        for i,y in enumerate((30,40,50,60,55,50,43)):
            events,_=tracker.update([(20,y)],i*.1);got.extend(events)
        self.assertEqual([e["direction"] for e in got],["down","up"])
    def test_gap_does_not_invent_crossing(self):
        tracker=CrossingTracker(50,4,55,.3,2)
        tracker.update([(30,35)],0)
        events,_=tracker.update([(30,65)],1.0)
        self.assertEqual(events,[])
    def test_stale_timestamp_refused(self):
        tr=CrossingTracker(50);tr.update([],1.)
        with self.assertRaisesRegex(ValueError,"time"):tr.update([],1.)

class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.config={"fixed_camera":True,"camera_id":"synthetic","visibility_calibration":{"method":"surveyed_landmark_contrast",
                "reference_id":"simulated-clear","camera_id":"synthetic","landmarks":[
                {"distance_m":100,"clear_contrast":.33,"target":[0,0,.2,.2],"background":[.2,0,.4,.2]},
                {"distance_m":200,"clear_contrast":.33,"target":[0,.4,.2,.6],"background":[.2,.4,.4,.6]}]}}
        self.frame=np.full((100,100,3),100,np.uint8)
    def test_no_calibration_unknown(self):
        vis=LandmarkVisibility(self.frame.shape,{})
        self.assertIsNone(vis.process(self.frame,(0,0),True)[0])
    def test_visible_interval(self):
        self.frame[:20,:20]=200
        vis=LandmarkVisibility(self.frame.shape,self.config)
        self.assertEqual(vis.process(self.frame,(0,0),True)[0],[100,200])
    def test_inverted_landmark_withholds(self):
        self.frame[40:60,:20]=200
        vis=LandmarkVisibility(self.frame.shape,self.config)
        self.assertIsNone(vis.process(self.frame,(0,0),True)[0])
    def test_camera_motion_withholds(self):
        self.frame[:20,:20]=200
        vis=LandmarkVisibility(self.frame.shape,self.config)
        self.assertIsNone(vis.process(self.frame,(2.,0),True)[0])
    def test_wrong_camera_refused(self):
        self.config["camera_id"]="wrong"
        with self.assertRaisesRegex(ValueError,"camera"):LandmarkVisibility(self.frame.shape,self.config)

class MetricsTests(unittest.TestCase):
    def test_unscored_and_classified(self):
        items=[{"condition":"snow","mean_snow_proxy_pct":2},{"condition":"rain","mean_snow_proxy_pct":0},
               {"condition":"unknown","mean_snow_proxy_pct":2},{"condition":"clear","mean_snow_proxy_pct":None}]
        c=confusion(items,1);self.assertEqual((c["tp"],c["tn"],c["unscored"],c["count"]),(1,1,2,2))
    def test_matched_crossings(self):
        e=lambda t,d:{"time_s":t,"direction":d}
        p=[e(1.4,"up"),e(1.7,"down")];q=[e(1.0,"up"),e(1.5,"down")]
        m=crossing_match(p,q,.5);self.assertEqual(m["event_match"]["matched"],2)
        self.assertEqual(m["direction_match"]["matched"],2)
        m=crossing_match([e(1.4,"unknown")],q,.5);self.assertEqual(m["direction_match"]["matched"],0)
    def test_outside_interval_error(self):
        m=visibility_match([{"time_s":0,"visibility_interval_m":[100,200]}],[{"time_s":0,"distance_m":300}])
        self.assertEqual(m["mean_outside_distance_m"],100)

class SyntheticTests(unittest.TestCase):
    def test_end_to_end_exact_evidence_and_abstention(self):
        with tempfile.TemporaryDirectory() as d:
            manifest=make_fixture(d);out=run(manifest)
            for engine in ("baseline","candidate"):
                self.assertEqual(out["results"][engine]["summary"]["evaluation"]["status"],"not evaluated")
                rows=out["results"][engine]["clips"]
                self.assertEqual(len(rows),5)
                self.assertTrue(all(r["visibility_metrics"] is None for r in rows))
                self.assertEqual([r["frames"] for r in rows],[40]*5)
            a,b=out["results"]["baseline"]["clips"],out["results"]["candidate"]["clips"]
            for l,r in zip(a,b):
                self.assertEqual([x["frame_sha256"] for x in l["rows"]],[x["frame_sha256"] for x in r["rows"]])
            exposure=next(r for r in b if r["id"]=="exposure_jump")
            self.assertTrue(any("illumination transient" in x.get("snow_status","") for x in exposure["rows"]))
            flake=next(r for r in b if r["id"]=="flake_motion")
            self.assertGreater(flake["mean_snow_proxy_pct"],0)

if __name__=="__main__":unittest.main()
