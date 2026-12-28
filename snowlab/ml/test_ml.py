import unittest
import numpy as np
from .model import train,predict,decision,TemporalFeatures
from .pilot import counts
class PilotTests(unittest.TestCase):
    def test_fit_actual_weights_not_hardcoded(self):
        x=np.array([[0,0,0,0],[.1,0,.1,0],[1,0,1,0],[1.1,0,1.1,0]])
        y=np.array([0,0,1,1]);w=np.ones(4)
        a=train(x,y,w);b=train(x,1-y,w)
        self.assertGreater(predict(a,x[-1]),predict(a,x[0]))
        self.assertAlmostEqual(predict(a,x[-1])+predict(b,x[-1]),1)
        self.assertEqual(a,train(x,y,w))
    def test_eligibility(self):
        f=TemporalFeatures()
        for i in range(10):f.process(np.zeros((100,100,3),np.uint8))
        self.assertIsNone(f.features())
        self.assertIsNone(decision(None))
        self.assertIsNone(decision(.5))
        self.assertEqual(decision(.6),"snow")
        self.assertEqual(decision(.4),"no_snow")
    def test_abstention(self):
        r=counts([{"truth":"snow","group":"a","decision":None},{"truth":"no_snow","group":"b","decision":"no_snow"}])
        self.assertEqual(r["coverage"],.5)
        self.assertEqual(r["balanced_accuracy_abstention_is_error"],.5)
        self.assertIsNone(r["balanced_accuracy_classified"])
if __name__=="__main__": unittest.main()
