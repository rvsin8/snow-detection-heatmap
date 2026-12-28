"""Create wholly synthetic recorded input; no real cameras are accessed."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def make(path,seconds=3,fps=12):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    w,h=320,240;rng=np.random.default_rng(419)
    texture=rng.integers(25,105,(h,w),dtype=np.uint8)
    texture=cv2.GaussianBlur(texture,(3,3),0)
    for i in range(30):
        x,y=int(rng.integers(4,w-12)),int(rng.integers(4,h-12));cv2.rectangle(texture,(x,y),(x+7,y+7),int(rng.integers(110,160)),-1)
    base=cv2.cvtColor(texture,cv2.COLOR_GRAY2BGR)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
    if not writer.isOpened():raise RuntimeError("Could not create synthetic AVI")
    for k in range(int(seconds*fps)):
        a=base.copy()
        for i in range(28):
            x=(i*13+k*2)%280+20;y=(i*19+k*5)%130+10;cv2.circle(a,(x,y),1,(235,235,235),-1)
        writer.write(a)
    writer.release();return path
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("path",type=Path);a=p.parse_args();print(make(a.path))
