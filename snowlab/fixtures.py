"""Synthetic engineering fixtures; never evidence of real weather accuracy."""
import json
from pathlib import Path
import cv2
import numpy as np
from .manifest import sha256

def make_fixture(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    width,height=320,240;fps=10.;rng=np.random.default_rng(1249)
    background=rng.integers(35,100,(height,width),dtype=np.uint8)
    background=cv2.GaussianBlur(background,(3,3),0)
    for j in range(18):
        x=int(rng.integers(5,width-5));y=int(rng.integers(5,height-5))
        cv2.rectangle(background,(x,y),(min(width-1,x+7),min(height-1,y+8)),int(rng.integers(110,150)),-1)
    bg=cv2.cvtColor(background,cv2.COLOR_GRAY2BGR)
    clips=[]
    for label,condition in (("clear","clear"),("flake_motion","light_snow"),("headlights","clear"),("exposure_jump","clear"),("thin_rain","rain")):
        file=directory/(label+".avi")
        out=cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*"MJPG"),fps,(width,height))
        if not out.isOpened():raise RuntimeError("fixture writer unavailable")
        for k in range(40):
            frame=bg.copy()
            if label=="flake_motion":
                for i in range(30):
                    x=int((13*i+k*2)%280+20);y=int((19*i+k*5)%130+10)
                    cv2.circle(frame,(x,y),1,(235,235,235),-1)
            if label=="headlights":
                cv2.circle(frame,(30+k*6,75),15,(255,255,255),-1)
            if label=="exposure_jump" and k>=20:
                frame=np.clip(frame.astype(int)+55,0,255).astype(np.uint8)
            if label=="thin_rain":
                for i in range(7):
                    x=int((40*i+k*3)%280+20);y=int((19*i+k*5)%100+15)
                    cv2.line(frame,(x,y),(x+1,y+15),(230,230,230),1)
            out.write(frame)
        out.release()
        clips.append({"id":label,"storm_id":"synthetic-"+label,"path":file.name,"sha256":sha256(file),
                      "kind":"synthetic","split":"synthetic","condition":condition,"fixed_camera":True,
                      "timestamp_policy":"explicit_cfr","label_basis":"deterministic generator; not real weather"})
    manifest=directory/"manifest.json"
    manifest.write_text(json.dumps({"schema_version":1,"clips":clips},indent=2)+"\n")
    return manifest
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path)
    print(make_fixture(p.parse_args().directory))
