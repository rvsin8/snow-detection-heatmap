"""Explicit synthetic-only demonstration. Never invoked by normal server startup."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from .fixture import make

HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=8765);a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="snowfield-synthetic-demo-") as d:
        root=Path(d);make(root/"demo.avi")
        config=json.loads((HERE/"example-config.json").read_text())
        config["review_policy_path"]=str(HERE.parent/"product"/"ops-policy.json")
        path=root/"config.json";path.write_text(json.dumps(config))
        print("Synthetic recorded demo only; no camera hardware or RTSP connection. Ctrl-C to stop.",flush=True)
        child=subprocess.Popen([sys.executable,"-m","liveops.server","--config",str(path),"--port",str(a.port)],cwd=HERE.parent)
        try:return child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:child.terminate();child.wait(timeout=8)
            return 0
if __name__=="__main__":sys.exit(main())
