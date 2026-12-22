"""Build a self-contained local review desk; embed optional saved reports only."""
import argparse
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def build(output,reports,exclude):
    policy_file=HERE/"ops-policy.json"
    policy=json.loads(policy_file.read_text())
    embedded=[]
    for path in reports:
        raw=Path(path).read_bytes()
        report=json.loads(raw)
        if report.get("schema_version")!=1 or not report.get("results"):raise ValueError("unsupported report schema")
        omitted=[]
        for result in report["results"].values():
            omitted.extend(c["id"] for c in result["clips"] if c["id"] in exclude)
            result["clips"]=[c for c in result["clips"] if c["id"] not in exclude]
        if any(not result["clips"] for result in report["results"].values()):raise ValueError("report has no remaining sessions")
        report["report_bytes_sha256"]=hashlib.sha256(raw).hexdigest()
        report["report_transfer_scope"]="Embedded original report bytes (unsigned)" if not omitted else "Screened subset of unsigned source report; omitted session IDs: "+", ".join(sorted(set(omitted)))
        embedded.append(report)
    payload={"schema_version":1,"policy":policy,"policy_sha256":hashlib.sha256(policy_file.read_bytes()).hexdigest(),"reports":embedded}
    encoded=json.dumps(payload,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    template=(HERE/"desk.html").read_text()
    for marker in ("__EMBEDDED__","__OPS_LIBRARY__","__DESK_CONTROLLER__"):
        if template.count(marker)!=1:raise ValueError("template marker missing or duplicate: "+marker)
    for script in ("ops.js","desk.js"):
        if "</script" in (HERE/script).read_text().lower():raise ValueError("Unsafe inline script marker")
    html=template.replace("__OPS_LIBRARY__",(HERE/"ops.js").read_text()).replace("__DESK_CONTROLLER__",(HERE/"desk.js").read_text()).replace("__EMBEDDED__",encoded)
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(html)
    return len(embedded)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);p.add_argument("--report",type=Path,action="append",default=[]);p.add_argument("--exclude",action="append",default=[]);a=p.parse_args();print("Built local review desk with",build(a.output,a.report,a.exclude),"report(s)")
