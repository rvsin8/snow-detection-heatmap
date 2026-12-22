import unittest
from snowlab.candidate import CrossingTracker
from snowlab.guarded_tracker import discard_clipped

class ClippedTrackerTests(unittest.TestCase):
    def test_clipped_shrinking_blob_no_false_reversal(self):
        # Synthetic geometric control: apparent centroid moves up/down as a
        # foreground blob clips the fixed crop, not a reliable full object.
        boxes=[(20,30,20,40),(20,20,20,34),(20,30,20,40)]
        roi=(0,20,100,100);raw=CrossingTracker(50,3,25,.5,2)
        guarded=CrossingTracker(50,3,25,.5,2);raw_events=[];guard_events=[]
        for i,box in enumerate(boxes):
            def centers(bb):return [(x+w/2,y+h/2) for x,y,w,h in bb]
            e,_=raw.update(centers([box]),i*.1);raw_events.extend(e)
            allowed=discard_clipped([box],guarded,roi)
            e,_=guarded.update(centers(allowed),i*.1);guard_events.extend(e)
        # Raw fixture starts at center line, then goes up and down; use stronger
        # separate actual-side case below for reversal. The guard never invents.
        self.assertEqual(guard_events,[])
    def test_unclipped_track_reliably_crosses_while_other_blob_clips(self):
        tr=CrossingTracker(50,3,25,.5,2)
        events=[]
        for i,y in enumerate((30,40,50,60,70)):
            boxes=[(7,y-4,8,8),(70,20,10,12)]
            valid=discard_clipped(boxes,tr,(0,20,100,100))
            e,_=tr.update([(x+w/2,b+h/2) for x,b,w,h in valid],i*.1);events.extend(e)
        self.assertEqual([e["direction"] for e in events],["down"])
    def test_actual_apparent_reversal_guarded(self):
        # A constantly top-clipped blob changes height and its apparent center
        # crosses upward then downward despite no full-object observation.
        boxes=[(30,20,20,80),(30,20,20,40),(30,20,20,80)]
        raw=CrossingTracker(50,3,30,.5,2);guard=CrossingTracker(50,3,30,.5,2)
        raw_events=[];guard_events=[]
        c=lambda bs:[(x+w/2,y+h/2) for x,y,w,h in bs]
        for i,b in enumerate(boxes):
            e,_=raw.update(c([b]),i*.1);raw_events+=e
            e,_=guard.update(c(discard_clipped([b],guard,(0,20,100,120))),i*.1);guard_events+=e
        self.assertEqual([e["direction"] for e in raw_events],["up","down"])
        self.assertEqual(guard_events,[])

if __name__=="__main__":unittest.main()
