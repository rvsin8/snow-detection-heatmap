"""Explicit opt-in source acquisition: HTTPS, attribution and exact byte hashes."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import Request,urlopen
from .manifest import sha256

def fetch(manifest_path):
    path=Path(manifest_path).resolve();manifest=json.loads(path.read_text())
    for clip in manifest["clips"]:
        if clip["kind"]!="real":continue
        if not clip.get("license") or "awaiting review" in clip["license"].lower():raise ValueError("license not ready: "+clip["id"])
        if not clip.get("author") or not clip.get("license_url"):raise ValueError("missing attribution")
        url=clip["download_url"];parsed=urlparse(url)
        if parsed.scheme!="https" or parsed.hostname not in ("upload.wikimedia.org","raw.githubusercontent.com"):
            raise ValueError("unapproved public-media host")
        out=(path.parent/clip["path"]).resolve()
        if not out.is_relative_to(path.parent):raise ValueError("unsafe media path")
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            if sha256(out)!=clip["sha256"]:raise ValueError("existing file hash mismatch: "+str(out))
            print("Verified",clip["id"]);continue
        with NamedTemporaryFile(dir=out.parent,delete=False) as tmp:
            temporary=Path(tmp.name)
            try:
                with urlopen(Request(url,headers={"User-Agent":"Snowfield-reproducibility/1.0 (explicit media acquisition)"}),timeout=60) as r:
                    final=urlparse(r.geturl())
                    if final.scheme!="https" or final.hostname not in ("upload.wikimedia.org","raw.githubusercontent.com"):raise ValueError("unsafe redirect")
                    while block:=r.read(1<<20):tmp.write(block)
                tmp.close()
                if sha256(temporary)!=clip["sha256"]:raise ValueError("download hash mismatch")
                os.replace(temporary,out);print("Verified",clip["id"])
            finally:temporary.unlink(missing_ok=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);a=p.parse_args();fetch(a.manifest)
