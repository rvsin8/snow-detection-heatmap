"""Run the fixed model on a local clip; prototype decision support only."""
import argparse,json
from pathlib import Path
import cv2
from .model import digest,extract,predict,decision

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("clip",type=Path)
    p.add_argument("--weights",type=Path,default=Path(__file__).with_name("weights.json"))
    p.add_argument("--baseline-root",type=Path,default=Path(__file__).resolve().parents[2])
    a=p.parse_args()
    cv2.setNumThreads(1)
    m=json.loads(a.weights.read_text())
    if m["code_sha256"]!=digest(Path(__file__).with_name("model.py")):raise ValueError("model/feature code mismatch")
    x=extract(a.clip,a.baseline_root)
    score=predict(m,x["features"])
    print(json.dumps({"status":"experimental, human review required","input_sha256":digest(a.clip),"model_sha256":digest(a.weights),"score_not_probability":score,"decision":decision(score),"evidence":x},indent=2))
if __name__=="__main__":main()
