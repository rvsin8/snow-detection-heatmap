"""Conservative image-proxy and matched-event candidate pipeline."""
from dataclasses import dataclass
import math
import cv2
import numpy as np

def bounds(rect,shape):
    if len(rect)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in rect):
        raise ValueError("ROI must be four finite normalized coordinates")
    x0,y0,x1,y1=rect
    if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError("invalid ROI")
    h,w=shape[:2]
    box=(round(x0*w),round(y0*h),round(x1*w),round(y1*h))
    if box[2]-box[0]<2 or box[3]-box[1]<2:raise ValueError("ROI too small")
    return box

def mask_box(shape,rect):
    a,b,c,d=bounds(rect,shape); mask=np.zeros(shape[:2],np.uint8);mask[b:d,a:c]=255
    return mask

def shift_background(previous,current):
    """Estimate local translation from tracked corners, not raw peak brightness."""
    points=cv2.goodFeaturesToTrack(previous,maxCorners=120,qualityLevel=.025,minDistance=7)
    if points is None or len(points)<8:return None
    tracked,status,_=cv2.calcOpticalFlowPyrLK(previous,current,points,None)
    if tracked is None:return None
    valid=(status.ravel()==1)
    if valid.sum()<8:return None
    offsets=(tracked-points).reshape(-1,2)[valid]
    center=np.median(offsets,axis=0)
    inlier=np.linalg.norm(offsets-center,axis=1)<1.5
    if inlier.sum()<8 or inlier.mean()<.65:return None
    return tuple(float(x) for x in np.median(offsets[inlier],axis=0))

class SnowProxy:
    def __init__(self,shape,config):
        self.mask=mask_box(shape,config.get("snow_roi",[.05,.05,.95,.7]))
        self.area=int(np.count_nonzero(self.mask))
        self.previous=None
        self.shape=shape[:2]
        self.fixed_camera=bool(config.get("fixed_camera",False))
    def process(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        zero=np.zeros(gray.shape,np.uint8)
        prev,self.previous=self.previous,gray
        if prev is None:return None,zero,"warming up",False,None
        shift=shift_background(prev,gray)
        if shift is None:
            if not self.fixed_camera:return None,zero,"insufficient static corners",False,None
            shift=(0.,0.);status="declared fixed camera; shift unverified"
        else:status="corner-stabilized"
        dx,dy=shift
        if max(abs(dx),abs(dy))>max(3,min(gray.shape)*.03):
            return None,zero,"large camera motion; proxy withheld",False,shift
        transform=np.float32([[1,0,dx],[0,1,dy]])
        aligned=cv2.warpAffine(prev,transform,(gray.shape[1],gray.shape[0]),borderMode=cv2.BORDER_REFLECT)
        diff=gray.astype(np.int16)-aligned.astype(np.int16)
        offset=float(np.median(diff[self.mask>0]))
        if abs(offset)>15:return None,zero,"illumination transient; proxy withheld",False,shift
        background_corrected=np.abs(diff-offset)
        # Top-hat isolates small bright structures rather than globally bright headlights.
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
        residual=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,kernel)
        bright=((gray>160)&(residual>15)&(background_corrected>10)&(self.mask>0)).astype(np.uint8)
        # Suppress blobs near saturated large bright objects in either frame.
        reject=np.zeros(gray.shape,np.uint8)
        hot=np.maximum(gray,aligned)
        n,labels,stats,_=cv2.connectedComponentsWithStats((hot>=245).astype(np.uint8))
        large=max(25,round(self.area*.002))
        for k in range(1,n):
            if stats[k,cv2.CC_STAT_AREA]>=large:reject[labels==k]=1
        reject=cv2.dilate(reject,np.ones((9,9),np.uint8))
        bright[reject>0]=0
        n,labels,stats,_=cv2.connectedComponentsWithStats(bright)
        candidates=np.zeros_like(bright)
        max_flake=max(12,round(self.area*.0008))
        for k in range(1,n):
            a=stats[k,cv2.CC_STAT_AREA]
            w,h=stats[k,cv2.CC_STAT_WIDTH],stats[k,cv2.CC_STAT_HEIGHT]
            thin_streak=max(w,h)>8 and max(w,h)>4*min(w,h)
            if 1<=a<=max_flake and not thin_streak:candidates[labels==k]=255
        return 100*int(np.count_nonzero(candidates))/self.area,candidates,status,True,shift

class LandmarkVisibility:
    """A clear-reference contrast interval, not trained meteorological range."""
    def __init__(self,shape,config):
        self.cal=config.get("visibility_calibration")
        self.landmarks=[]
        if self.cal is not None:
            if self.cal.get("method")!="surveyed_landmark_contrast" or not self.cal.get("reference_id") or not self.cal.get("camera_id"):
                raise ValueError("calibration must name surveyed method, clear reference and camera")
            if not config.get("fixed_camera") or config.get("camera_id")!=self.cal["camera_id"]:
                raise ValueError("landmark calibration requires a declared matching fixed camera")
            self.landmarks=sorted(self.cal.get("landmarks",[]),key=lambda x:x["distance_m"])
            if len(self.landmarks)<2:raise ValueError("at least two surveyed landmarks required")
            last=0.
            for lm in self.landmarks:
                d,c=lm["distance_m"],lm["clear_contrast"]
                if not (math.isfinite(d) and d>last and math.isfinite(c) and 0<c<=1):
                    raise ValueError("invalid landmark distances or contrast")
                last=d
                bounds(lm["target"],shape);bounds(lm["background"],shape)
            self.threshold=float(self.cal.get("contrast_ratio_threshold",.35))
            if not 0<self.threshold<=1:raise ValueError("invalid ratio threshold")
        self.shape=shape
    def process(self,frame,shift,snow_valid):
        if not self.landmarks:return None,"no surveyed calibration"
        if not snow_valid or shift is None or max(abs(x) for x in shift)>1.5:
            return None,"scene alignment/illumination not established"
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        def mean(rect):
            a,b,c,d=bounds(rect,gray.shape);return float(gray[b:d,a:c].mean())
        tested=[]
        for lm in self.landmarks:
            a,b=mean(lm["target"]),mean(lm["background"])
            # Underexposure and saturation prevent useful contrast inference.
            if max(a,b)<12 or min(a,b)>242:return None,"landmark image exposure inadequate"
            contrast=abs(a-b)/(a+b+1e-9)
            tested.append((lm["distance_m"],contrast/lm["clear_contrast"]>=self.threshold))
        seen=[d for d,visible in tested if visible]
        unseen=[d for d,visible in tested if not visible]
        low=max(seen,default=0); high=min(unseen,default=None)
        if high is not None and low>=high:return None,"landmarks inconsistent; interval withheld"
        return [low,high],"surveyed contrast interval"

@dataclass
class Track:
    identity:int
    center:tuple
    side:int
    hits:int
    last_time:float

class CrossingTracker:
    """Association and hysteresis; one event per observed side transition."""
    def __init__(self,line_y,band_px=6,max_step_px=55,max_gap_s=.4,min_hits=2):
        self.line=line_y;self.band=band_px;self.maxstep=max_step_px
        self.maxgap=max_gap_s; self.minhits=min_hits;self.tracks={};self.nextid=1
        self.last_time=-1.
    def side(self,y):
        return -1 if y<self.line-self.band else 1 if y>self.line+self.band else 0
    def update(self,centroids,t):
        if t<=self.last_time:raise ValueError("tracker requires increasing media times")
        self.last_time=t
        self.tracks={i:tr for i,tr in self.tracks.items() if t-tr.last_time<=self.maxgap}
        matches=[]
        for i,track in self.tracks.items():
            for j,p in enumerate(centroids):
                d=math.dist(track.center,p)
                if d<=self.maxstep:matches.append((d,i,j))
        used_tracks=set();used_points=set();events=[]; assignments={}
        for d,i,j in sorted(matches):
            if i in used_tracks or j in used_points:continue
            used_tracks.add(i);used_points.add(j);track=self.tracks[i];p=centroids[j];side=self.side(p[1])
            track.hits+=1
            if side and track.side and side!=track.side and track.hits>=self.minhits:
                events.append({"time_s":t,"direction":"down" if side>0 else "up","track_id":i})
            if side:track.side=side
            track.center=p;track.last_time=t;assignments[j]=i
        for j,p in enumerate(centroids):
            if j not in used_points:
                i=self.nextid;self.nextid+=1
                self.tracks[i]=Track(i,p,self.side(p[1]),1,t);assignments[j]=i
        return events,assignments

class RoadMotion:
    def __init__(self,shape,config):
        h,w=shape[:2]; self.mask=mask_box(shape,config.get("road_roi",[0,.35,1,1]))
        self.min_area=max(120,round(h*w*.008))
        self.subtract=cv2.createBackgroundSubtractorMOG2(history=300,varThreshold=42,detectShadows=False)
        self.tracker=CrossingTracker(round(h*config.get("line_y_fraction",.6)),
            band_px=max(3,round(h*.012)),max_step_px=max(12,round(w*.09)))
        self.started=None;self.motion_was_ok=False
    def process(self,frame,t,motion_ok=True):
        if not motion_ok:
            # Relearn background after a camera/exposure instability. Never bridge gaps.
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
        if t-self.started<1.0:return [],[]
        centers=[(x+w/2,y+h/2) for x,y,w,h in boxes]
        events,assignments=self.tracker.update(centers,t)
        return events,[{"box":box,"track_id":assignments[i]} for i,box in enumerate(boxes)]

class Candidate:
    def __init__(self,shape,config):
        self.snow=SnowProxy(shape,config);self.road=RoadMotion(shape,config)
        self.visibility=LandmarkVisibility(shape,config);self.anchor=None
    def process(self,frame,t):
        pct,candidates,status,valid,shift=self.snow.process(frame)
        # Absolute displacement from the run anchor is required for calibrated geometry;
        # tiny inter-frame shifts alone do not establish the fixed landmark ROI.
        reference_shift=None
        if self.visibility.landmarks:
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if self.anchor is None:self.anchor=gray
            reference_shift=shift_background(self.anchor,gray)
        interval,vis_status=self.visibility.process(frame,reference_shift,valid)
        motion_ok=valid and shift is not None and max(abs(x) for x in shift)<=1.5
        events,tracks=self.road.process(frame,t,motion_ok)
        return {"snow_proxy_pct":pct,"valid":valid,"snow_status":status,"visibility_proxy":None,
                "visibility_interval_m":interval,"visibility_status":vis_status,
                "crossings":events,"tracks":tracks,"shift_px":shift,
                "snow_candidate_pixels":int(np.count_nonzero(candidates))}
