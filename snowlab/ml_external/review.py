"""Prepare local evidence for manual annotation; never assign weather automatically."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from .catalog import inspect_media

def review(path,output):
    evidence=inspect_media(path)
    cap=cv2.VideoCapture(str(path))
    duration=evidence["duration_s"]
    targets=[duration*x for x in (.1,.3,.5,.7,.9)]
    # A contiguous sequence in the middle complements widely spaced scene views.
    targets += [duration*.5 + i*.12 for i in range(1,6)]
    targets=[min(duration-.1,t) for t in targets]
    tiles=[];pts=[];cv2.setNumThreads(1)
    try:
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_MSEC,1000*t)
            ok,frame=cap.read()
            if not ok:raise ValueError("failed review sample")
            timestamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            h,w=frame.shape[:2];scale=min(384/w,216/h)
            s=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
            tile=np.full((246,384,3),20,np.uint8);y=(216-s.shape[0])//2;x=(384-s.shape[1])//2
            tile[y:y+s.shape[0],x:x+s.shape[1]]=s
            cv2.putText(tile,f"PTS {timestamp:.3f}s",(8,237),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            tiles.append(tile);pts.append(timestamp)
    finally:cap.release()
    output.mkdir(parents=True,exist_ok=False)
    cv2.imwrite(str(output/"local-review.jpg"),np.vstack([np.hstack(tiles[:5]),np.hstack(tiles[5:])]))
    record={"id":path.stem,"path":path.name,"sha256":evidence["sha256"],"source_url":"","download_url":"","license":"","license_url":"","rights_basis":"","author":"","creator_key":"","event_key":"","camera_key":"","group":"","label_basis":"","condition":"unknown","role":"excluded","scene":"unknown","lighting":"unknown","camera_motion":"unknown","motion_type":"unknown","review_evidence":evidence,"review_sample_actual_pts_s":pts,"review_note":"Play actual footage before assigning condition; visible falling snow differs from ground snow, blowing powder, sleet, rain, fog and glass. No source rights inferred by this program. Do not publish local review imagery."}
    (output/"unreviewed-record.json").write_text(json.dumps(record,indent=2)+"\n")
    return record
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("clip",type=Path);p.add_argument("output",type=Path);a=p.parse_args();review(a.clip,a.output)
