"""Low-dimensional temporal classifier, explicitly fitted from clip-level labels.
No ground-snow, visibility-range, or accumulation inference.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

FEATURES = (
    "moving_compact_bright_fraction",
    "moving_elongated_bright_fraction",
    "temporal_bright_activity_fraction",
    "motion_fraction",
)
BASELINE_BLOB="d4a2197d6d37f1ef215339cf6737c64d19096735"
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class TemporalFeatures:
    def __init__(self):
        self.previous=None
        self.samples=[]
        self.attempted=0
        self.kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    def process(self,bgr):
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        h,w=gray.shape
        scale=min(1.,320/max(h,w))
        if scale<1:
            gray=cv2.resize(gray,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
        prev,self.previous=self.previous,gray
        if prev is None:return
        self.attempted+=1
        points=cv2.goodFeaturesToTrack(prev,100,.025,5)
        if points is None or len(points)<8:return
        nxt,status,_=cv2.calcOpticalFlowPyrLK(prev,gray,points,None)
        if nxt is None:return
        offsets=(nxt-points).reshape(-1,2)[status.ravel()==1]
        if len(offsets)<8:return
        shift=np.median(offsets,axis=0)
        inliers=np.linalg.norm(offsets-shift,axis=1)<1.5
        if inliers.sum()<8 or inliers.mean()<.65:return
        dx,dy=np.median(offsets[inliers],axis=0)
        if max(abs(dx),abs(dy))>max(3,min(gray.shape)*.03):return
        prev=cv2.warpAffine(prev,np.float32([[1,0,dx],[0,1,dy]]),(gray.shape[1],gray.shape[0]),borderMode=cv2.BORDER_REFLECT)
        delta=gray.astype(np.int16)-prev.astype(np.int16)
        offset=np.median(delta)
        if abs(offset)>15:return
        residual=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,self.kernel)
        moving=(np.abs(delta-offset)>12)
        mask=(moving&(residual>12)&(gray>80)).astype(np.uint8)
        margin=8
        mask[:margin,:]=mask[-margin:,:]=0
        mask[:,:margin]=mask[:,-margin:]=0
        area=mask.size
        n,_,stats,_=cv2.connectedComponentsWithStats(mask)
        compact=elongated=0
        for _,_,w,h,a in stats[1:]:
            if a<=max(24,area*.001):
                if max(w,h)<=3*min(w,h):compact+=a
                else:elongated+=a
        activity=mask.sum()/area
        self.samples.append([compact/area,elongated/area,activity,float(moving.mean())])
    def features(self):
        if self.attempted<4 or len(self.samples)<4 or len(self.samples)/self.attempted<.5:return None
        med=np.median(self.samples,axis=0)
        return np.log1p(1000*med)

def train(x,y,w):
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)
    if len(x)!=len(y) or len(x)!=len(w) or len(set(y))!=2:raise ValueError("fit requires both classes")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(w)) or not np.all(w>0):raise ValueError("invalid fit input")
    mu=np.average(x,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.2)
    z=(x-mu)/scale
    z=np.column_stack([z,np.ones(len(x))])
    w=w/w.sum()
    beta=np.zeros(z.shape[1]);reg=np.array([.5]*(len(beta)-1)+[0.])
    for i in range(200):
        p=1/(1+np.exp(-np.clip(z@beta,-35,35)))
        grad=z.T@(w*(p-y))+reg*beta
        hess=z.T@((w*p*(1-p))[:,None]*z)+np.diag(reg)+1e-8*np.eye(len(beta))
        step=np.linalg.solve(hess,grad)
        beta-=step
        if np.max(np.abs(step))<1e-10:break
    return {"schema_version":1,"features":list(FEATURES),"mean":mu.tolist(),"scale":scale.tolist(),"weights":beta[:-1].tolist(),"intercept":float(beta[-1]),"iterations":i+1,"l2":.5}

def predict(model,x):
    if model["features"]!=list(FEATURES):raise ValueError("feature mismatch")
    if x is None:return None
    z=(np.asarray(x)-model["mean"])/model["scale"]
    score=1/(1+np.exp(-np.clip(z@model["weights"]+model["intercept"],-35,35)))
    return float(score)

def decision(score):
    if score is None or .4<score<.6:return None
    return "snow" if score>=.6 else "no_snow"

def extract(path,baseline_root):
    # Baseline processes every frame, with exact original detector and fixed earlier protocol.
    import sys
    baseline=Path(baseline_root)/"detectors/snow_detector.py"
    b=baseline.read_bytes()
    if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=BASELINE_BLOB:raise ValueError("baseline mismatch")
    import importlib.util
    spec=importlib.util.spec_from_file_location("frozen_snow_detector",baseline)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    det=mod.SnowDetector(); feat=TemporalFeatures()
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError("unreadable media")
    origin=None;prev_t=-1.;next_sample=0.; n=0;base=[];fps=cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if origin is None:origin=t
            t-=origin
            if not np.isfinite(t) or t<=prev_t:raise ValueError("invalid media timestamps")
            prev_t=t;n+=1
            h,w=frame.shape[:2];s=min(1.,640/max(h,w))
            if s<1:frame=cv2.resize(frame,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
            _,_,m=det.process(frame)
            if t>=1:base.append(m["intensity_pct"])
            if t>=next_sample:
                if t>=1:feat.process(frame)
                next_sample=(int(t*5)+1)/5
    finally:cap.release()
    if not base:raise ValueError("short clip")
    f=feat.features()
    return {"frames":n,"fps":fps,"duration_last_pts_s":prev_t,"features":None if f is None else f.tolist(),"pairs":feat.attempted,"valid_pairs":len(feat.samples),"baseline_proxy_pct":float(np.mean(base))}
