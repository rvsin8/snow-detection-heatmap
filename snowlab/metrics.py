"""Metrics computed only where corresponding reference labels are supplied."""
from math import fsum

def snow_present(condition):
    if condition in ("snow","light_snow","heavy_snow"):return True
    if condition in ("rain","clear"):return False
    return None

def confusion(clips, threshold):
    counts=dict(tp=0,tn=0,fp=0,fn=0,unscored=0)
    for c in clips:
        truth=snow_present(c["condition"]); x=c.get("mean_snow_proxy_pct")
        if truth is None or x is None:counts["unscored"]+=1;continue
        pred=x>=threshold
        counts[("tp" if pred else "fn") if truth else ("fp" if pred else "tn")]+=1
    n=counts["tp"]+counts["tn"]+counts["fp"]+counts["fn"]
    def ratio(a,b):return a/b if b else None
    return {**counts,"count":n,"accuracy":ratio(counts["tp"]+counts["tn"],n),
            "precision":ratio(counts["tp"],counts["tp"]+counts["fp"]),
            "recall":ratio(counts["tp"],counts["tp"]+counts["fn"])}

def crossing_match(pred, truth, tolerance):
    """Max-cardinality, then least total time error, ordered one-to-one matching.
    For direction-aware evaluation, unknown is not accepted as correct direction.
    """
    p=sorted(pred,key=lambda x:x["time_s"]);q=sorted(truth,key=lambda x:x["time_s"])
    def solve(direction):
        # DP row entries: (number matched, negative total absolute time error).
        row=[(0,0.0)]*(len(q)+1)
        for a in p:
            nxt=[(0,0.0)]
            for j,b in enumerate(q):
                best=max(nxt[-1],row[j+1])
                e=abs(a["time_s"]-b["time_s"])
                if e<=tolerance and (not direction or a["direction"]==b["direction"]!="unknown"):
                    best=max(best,(row[j][0]+1,row[j][1]-e))
                nxt.append(best)
            row=nxt
        n,err=row[-1]
        return {"matched":n,"extra":len(p)-n,"missed":len(q)-n,"mean_abs_time_error_s":-err/n if n else None}
    return {"count_error":len(p)-len(q),"event_match":solve(False),
            "direction_match":solve(True) if q and all(e["direction"]!="unknown" for e in q) else None}

def visibility_match(rows, truth, tolerance=.25):
    """Evaluate interval containment and point distance outside interval, not fake estimates."""
    records=[]
    for t in truth:
        r=min(rows,key=lambda x:abs(x["time_s"]-t["time_s"]),default=None)
        if not r or abs(r["time_s"]-t["time_s"])>tolerance or r.get("visibility_interval_m") is None:continue
        low,high=r["visibility_interval_m"]
        x=t["distance_m"]; error=max(low-x,0,x-high if high is not None else 0)
        records.append(error)
    return {"reference_count":len(truth),"matched_count":len(records),
            "interval_containment":sum(e==0 for e in records)/len(records) if records else None,
            "mean_outside_distance_m":fsum(records)/len(records) if records else None}
