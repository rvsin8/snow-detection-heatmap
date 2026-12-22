"""Retrospective candidate guard: clipped blobs cannot certify a center crossing.

See Intel overhead fixture diagnosis. This revision is not included in the
original frozen candidate's results. All snow and visibility processing remain
unchanged. The guard is geometry-based, not a learned vehicle classifier.
"""
import cv2
import numpy as np
from .candidate import Candidate, RoadMotion, bounds

def clipped(box,roi,margin=1):
    x,y,w,h=box;a,b,c,d=roi
    return x<=a+margin or y<=b+margin or x+w>=c-margin or y+h>=d-margin

def discard_clipped(boxes,tracker,roi,margin=1):
    valid=[];invalid=[]
    for box in boxes:
        (invalid if clipped(box,roi,margin) else valid).append(box)
    # A clipped blob invalidates preceding association for any overlapping
    # centroid, not tracks on other parts of the road. Do not infer full centroids.
    for identity,track in list(tracker.tracks.items()):
        px,py=track.center
        if any(x-margin<=px<=x+w+margin and y-margin<=py<=y+h+margin
               for x,y,w,h in invalid):
            tracker.tracks.pop(identity,None)
    return valid

class GuardedRoadMotion(RoadMotion):
    def __init__(self,shape,config):
        super().__init__(shape,config)
        self.roi=bounds(config.get("road_roi",[0,.35,1,1]),shape)
    def process(self,frame,t,motion_ok=True):
        if not motion_ok:
            if self.motion_was_ok:self.subtract=cv2.createBackgroundSubtractorMOG2(history=300,varThreshold=42,detectShadows=False)
            self.tracker.tracks.clear();self.started=None;self.motion_was_ok=False
            return [],[]
        if self.started is None:self.started=t
        self.motion_was_ok=True
        fg=self.subtract.apply(frame)
        fg=cv2.bitwise_and(fg,self.mask)
        fg=cv2.morphologyEx(cv2.medianBlur(fg,5),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        boxes=[cv2.boundingRect(c) for c in contours if self.min_area<=cv2.contourArea(c)<=np.count_nonzero(self.mask)*.5]
        if t-self.started<1.:return [],[]
        boxes=discard_clipped(boxes,self.tracker,self.roi)
        centers=[(x+w/2,y+h/2) for x,y,w,h in boxes]
        events,assignments=self.tracker.update(centers,t)
        return events,[{"box":box,"track_id":assignments[i]} for i,box in enumerate(boxes)]

class GuardedCandidate(Candidate):
    def __init__(self,shape,config):
        super().__init__(shape,config);self.road=GuardedRoadMotion(shape,config)
