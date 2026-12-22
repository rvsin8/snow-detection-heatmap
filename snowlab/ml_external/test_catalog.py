import unittest
from .catalog import validate,group_gate
from .run import metrics,wilson

def fixture(i,role="train",condition="snow",group=None):
    g=group or str(i)
    return dict(id=str(i),path=str(i)+".webm",sha256=f"{i:064x}",source_url="https://example.com/"+str(i),download_url="https://example.com/video"+str(i),license="CC0",license_url="https://example.com/license",rights_basis="explicit",author=g,creator_key=g,event_key=g,camera_key=g,group=g,label_basis="human review",condition=condition,role=role,scene="road",lighting="day",camera_motion="fixed",motion_type="real_time")

class TestCatalog(unittest.TestCase):
    def test_refuses_group_leakage(self):
        with self.assertRaisesRegex(ValueError,"related clips"):
            validate({"clips":[fixture(1,group="a"),fixture(2,"evaluation",group="a")]})
    def test_refuses_uncertain_rights(self):
        a=fixture(1);a["license"]="CC BY-NC 4.0"
        with self.assertRaisesRegex(ValueError,"rights"):
            validate({"clips":[a]})
    def test_refuses_prior_pilot(self):
        a=fixture(1,"evaluation");a["creator_key"]="logan"
        with self.assertRaisesRegex(ValueError,"prior pilot"):validate({"clips":[a]})
    def test_gate_requires_independent_groups_and_classes(self):
        a=[fixture(i,"train" if i<3 else "evaluation") for i in range(6)]
        self.assertFalse(group_gate(a)["pass"])
        for i,condition in enumerate(["rain","night_clear","ground_snow"],10):a.append(fixture(i,"evaluation",condition))
        for i in range(20,23):a.append(fixture(i,"train","rain"))
        self.assertTrue(validate({"clips":a})["pass"])
    def test_group_macro_ignores_group_clip_imbalance(self):
        rows=[{"truth":"snow","group":"a","x":"snow"}]*5+[{"truth":"snow","group":"b","x":None}]+[{"truth":"no_snow","group":"c","x":"no_snow"}]
        p=metrics(rows,"x");self.assertEqual(p["snow"]["group_macro_accuracy_including_abstentions"],.5)
        self.assertEqual(p["balanced_group_macro_accuracy"],.75)
        lo,hi=wilson(1,2);self.assertLess(lo,.1);self.assertGreater(hi,.9)
if __name__=="__main__":unittest.main()
