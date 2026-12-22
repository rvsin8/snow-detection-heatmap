(function(){
 const root=JSON.parse(document.getElementById("embedded").textContent);
 const api=SnowfieldOps,policy=root.policy,policyHash=root.policy_sha256,$=id=>document.getElementById(id);
 const $video=$("video"),$range=$("time");let sessions=[],manual=[],decisions={},aliases={},selectedKey=null,selectedId=null,mediaUrl=null,verified=false,mediaToken=0;
 const label={"visual-activity":"Sustained image activity","evidence-gap":"Evidence coverage gap","manual-checkpoint":"Manual checkpoint"};
 const pct=x=>(100*x).toFixed(1)+"%",time=t=>Number(t).toFixed(3)+" s";
 const node=(tag,text,className)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e};
 function selected(){return sessions.find(s=>s.key===selectedKey)}
 function allIncidents(){return sessions.flatMap(s=>api.sessionIncidents(s,policy,manual).incidents)}
 function activeIncident(){return allIncidents().find(i=>i.id===selectedId)}
 function aliasFor(s){const a=aliases[s.key]??{};return [a.site,a.camera].filter(Boolean).join(" / ")||s.record_id}
 function state(i){return decisions[i.id]?.state??"needs-inspection"}
 function resetMedia(){mediaToken++;verified=false;$video.pause();$video.removeAttribute("src");$video.load();if(mediaUrl)URL.revokeObjectURL(mediaUrl);mediaUrl=null;$("media-file").value="";$("media-status").textContent="Evidence-only mode. Attach matching local video to review it."}
 function openSession(key,retain=false){
   const s=sessions.find(r=>r.key===key);if(!s)return;
   const changed=selectedKey!==key;selectedKey=key;if(!retain)selectedId=null;
   if(changed)resetMedia();
   $("detail").classList.remove("hidden");$("clip-title").textContent=aliasFor(s);
   $("site").value=aliases[s.key]?.site??"";$("camera").value=aliases[s.key]?.camera??"";
   $("source").textContent=[s.kind+" recorded evidence",s.engine,s.split,"source label: "+s.source_condition,"source: "+(s.source_url||"not supplied"),"license: "+(s.license||"not supplied"),"media SHA-256: "+s.media_sha256,"report bytes SHA-256: "+(s.report_bytes_sha256??"not computed"),"unsigned source measurements; authenticity not established"].join(" · ");
   $range.min=s.rows[0].time_s;$range.max=Math.max(s.rows.at(-1).time_s,s.rows[0].time_s+.001);$range.value=s.rows[0].time_s;
   renderTimeline();renderFrame(Number($range.value));renderSummary();renderSessions();renderReview();
 }
 function renderSummary(){
   $("session-total").textContent=sessions.length.toString();const q=allIncidents(),pending=q.filter(i=>api.isPending(state(i))).length;
   $("incident-total").textContent=q.length+" / "+pending;
   $("coverage").textContent=selected()?pct(api.analyze(selected(),policy).valid_coverage_fraction):"—";
   $("export").disabled=!sessions.length;
 }
 function renderSessions(){
   const list=$("session-list");list.replaceChildren(...sessions.map(s=>{
     const b=node("button",undefined,"session-card");b.type="button";b.setAttribute("aria-current",String(s.key===selectedKey));
     const a=api.sessionIncidents(s,policy,manual),pending=a.incidents.filter(i=>api.isPending(state(i))).length;
     b.append(node("span",aliasFor(s),"session-title"),node("small",s.engine+" · "+s.kind+" · "+pct(a.valid_coverage_fraction)+" coverage"),node("small",pending+" pending reviews"));
     b.onclick=()=>{openSession(s.key);renderQueue()};return b
   }));
 }
 function renderQueue(){
   let items=allIncidents();const filter=$("filter").value;
   if(filter==="pending")items=items.filter(i=>api.isPending(state(i)));else if(filter!=="all")items=items.filter(i=>i.kind===filter);
   $("queue").replaceChildren(...items.map(i=>{
    const s=sessions.find(s=>s.key===i.session_key),b=node("button",undefined,"incident-card");b.type="button";b.dataset.kind=i.kind;b.setAttribute("aria-current",String(i.id===selectedId));
    b.append(node("small",aliasFor(s)+" · "+time(i.start_s)),node("strong",label[i.kind]),node("small",i.end_s===i.start_s?"Measured frame":time(i.end_s-i.start_s)+" recorded span"),node("span",state(i).replaceAll("-"," "),"badge"+(api.isPending(state(i))?" open":"")));
    b.onclick=()=>{selectedId=i.id;openSession(i.session_key,true);seek(i.start_s);renderQueue();renderReview()};return b
   }));
   $("queue-empty").classList.toggle("hidden",items.length>0);
   $("queue-empty").textContent=sessions.length?"No review cues in this filter. You can inspect any recorded session and add a manual checkpoint.":"No recorded sessions loaded. Import a Snowfield report to begin.";
 }
 function renderTimeline(){
   const s=selected(),svg=$("timeline"),NS="http://www.w3.org/2000/svg";if(!s)return;
   for(const e of svg.querySelectorAll(".trace,.cursor,.gap,.activity,.manual"))e.remove();
   const spans=api.intervals(s,policy),min=spans[0].start,max=spans.at(-1).end,range=Math.max(.001,max-min);
   const highest=s.rows.reduce((m,r)=>r.valid?Math.max(m,r.proxy_pct):m,Math.max(policy.activity_on_pct,.01));
   const x=t=>12+516*(t-min)/range,y=p=>88-77*p/highest;
   const element=(tag,attrs)=>{const e=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));svg.append(e);return e};
   for(const i of api.sessionIncidents(s,policy,manual).incidents){
    if(i.kind==="manual-checkpoint")element("line",{class:"manual",x1:x(i.start_s),x2:x(i.start_s),y1:8,y2:88});
    else element("rect",{class:i.kind==="evidence-gap"?"gap":"activity",x:x(i.start_s),y:8,width:Math.max(1,x(i.end_s)-x(i.start_s)),height:80});
   }
   let p=[];const flush=()=>{if(p.length)element("path",{class:"trace",d:p.join(" ")});p=[]};
   for(const z of spans){if(!z.valid){flush();continue}p.push((p.length?"L":"M")+x(z.start)+" "+y(z.value),"L"+x(z.end)+" "+y(z.value))}flush();
   element("line",{id:"cursor",class:"cursor",x1:x(min),x2:x(min),y1:8,y2:88});svg.dataset.min=min;svg.dataset.range=range;
 }
 function renderFrame(t){
   const s=selected();if(!s)return;const r=api.frameAt(s,t,policy);$("time-label").textContent=time(t);
   const svg=$("timeline"),cursor=$("cursor");if(cursor){const x=12+516*(t-Number(svg.dataset.min))/Number(svg.dataset.range);cursor.setAttribute("x1",String(x));cursor.setAttribute("x2",String(x))}
   $("proxy").textContent=r?.valid?r.proxy_pct.toFixed(3)+"%":"Unavailable";$("frame-status").textContent=r?r.valid?"Image proxy, not snowfall rate":String(r.invalid_reason??"Withheld measurement"):"No measured frame at this time";
   const interval=r?.visibility_interval_m;$("visibility").textContent=interval?(interval[1]===null?"≥ "+interval[0]+" m":interval[0]+"–"+interval[1]+" m"):"Unknown";
   $("visibility-status").textContent=r?.visibility_status??"No calibrated record";
   $("frame-hash").textContent=r?"Frame "+r.frame+" · measured "+time(r.time_s)+" · BGR SHA-256 "+r.frame_sha256:"No recorded frame digest.";
 }
 function seek(t){$range.value=Math.min(Number($range.max),Math.max(Number($range.min),t));if(verified)$video.currentTime=Number($range.value);renderFrame(Number($range.value))}
 function renderReview(){
   const i=activeIncident();$("review").classList.toggle("hidden",!i);if(!i)return;
   $("review-title").textContent=label[i.kind];$("incident-context").textContent=time(i.start_s)+" to "+time(i.end_s)+" · "+i.reason;
   $("incident-provenance").textContent="First frame "+(i.first_frame??"unavailable")+" · "+(i.first_frame_sha256??"no frame digest");
   let d=decisions[i.id]??{};$("disposition").value=d.state??"needs-inspection";$("reviewer").value=d.reviewer??"";$("note").value=d.note??"";
   $("review-status").textContent=d.reviewed_at_utc?"Decision saved locally at "+d.reviewed_at_utc:"No review decision saved.";
 }
 function loadReports(reports){
   // Validate every report before applying any changes.
   const incoming=reports.flatMap(r=>api.makeSessions(r)),merged=api.mergeSessions(sessions,incoming);sessions=merged.sessions;
   if(!selectedKey&&sessions.length)openSession(sessions[0].key);
   renderSummary();renderSessions();renderQueue();
   return merged;
 }
 async function jsonFile(f,asReport=false){
   if(f.size>64*1024*1024)throw Error("Report exceeds local 64 MiB limit");const bytes=await f.arrayBuffer(),data=JSON.parse(new TextDecoder().decode(bytes));
   if(asReport){let digest=null;try{digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("")}catch{}
    data.report_bytes_sha256=digest;data.report_transfer_scope="Exact imported bytes (unsigned; authenticity unverified)"}
   return data;
 }
 $("report-file").onchange=async()=>{try{const reports=await Promise.all([...$("report-file").files].map(f=>jsonFile(f,true)));const m=loadReports(reports);$("import-status").textContent=m.added+" recorded sessions added; "+m.duplicates+" identical sessions skipped."}catch(e){$("import-status").textContent="Import refused: "+e.message}finally{$("report-file").value=""}};
 $("restore-file").onchange=async()=>{try{const f=$("restore-file").files[0];if(!f)return;const result=api.restore(await jsonFile(f),sessions,policy,policyHash);decisions={...decisions,...result.decisions};aliases={...aliases,...result.aliases};const ids=new Set(manual.map(i=>i.id));manual.push(...result.manual.filter(i=>!ids.has(i.id)));if(selected())openSession(selectedKey,true);renderQueue();$("import-status").textContent=Object.keys(result.decisions).length+" decisions restored; "+result.ignored+" unmatched or unreviewed decisions skipped."}catch(e){$("import-status").textContent="Restore refused: "+e.message}finally{$("restore-file").value=""}};
 $("filter").onchange=renderQueue;
 $("save-alias").onclick=()=>{const s=selected();if(!s)return;aliases[s.key]=api.siteAlias($("site").value,$("camera").value);$("clip-title").textContent=aliasFor(s);renderSessions();renderQueue();$("import-status").textContent="Site/camera labels saved in this local session."};
 $("time").oninput=()=>seek(Number($range.value));$video.ontimeupdate=()=>{if(verified){$range.value=$video.currentTime;renderFrame($video.currentTime)}};
 $("media-file").onchange=async()=>{const f=$("media-file").files[0],s=selected();if(!f||!s)return;const token=++mediaToken;verified=false;$video.pause();$video.removeAttribute("src");$video.load();if(mediaUrl)URL.revokeObjectURL(mediaUrl);mediaUrl=null;
  $("media-status").textContent="Verifying whole-file SHA-256…";
  try{if(f.size>128*1024*1024)throw Error("Local video exceeds 128 MiB browser verification limit");const digest=await crypto.subtle.digest("SHA-256",await f.arrayBuffer());const h=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");if(token!==mediaToken)return;
   if(h!==s.media_sha256.toLowerCase())throw Error("Media SHA-256 mismatch; playback refused");mediaUrl=URL.createObjectURL(f);$video.src=mediaUrl;verified=true;$video.currentTime=Number($range.value);$("media-status").textContent="Local media bytes match SHA-256; measurements remain unsigned. Review follows elapsed playback time."
  }catch(e){if(token===mediaToken)$("media-status").textContent=e.message}};
 $video.onerror=()=>{if(verified)$("media-status").textContent="Media digest verified, but this browser could not decode the recording."};
 $("manual-add").onclick=()=>{try{const s=selected();if(!s)return;const i=api.manualCheckpoint(s,Number($range.value),policy,$("manual-note").value);if(manual.some(x=>x.id===i.id))throw Error("A manual checkpoint already exists at that frame");manual.push(i);selectedId=i.id;$("manual-note").value="";$("manual-status").textContent="Manual review checkpoint created from exact measured frame.";renderTimeline();renderFrame(Number($range.value));renderSummary();renderQueue();renderSessions();renderReview()}catch(e){$("manual-status").textContent=e.message}};
 $("save-review").onclick=()=>{try{const i=activeIncident();if(!i)return;decisions[i.id]=api.decision($("disposition").value,$("note").value,$("reviewer").value,new Date().toISOString());renderReview();renderQueue();renderSummary();renderSessions();$("review-status").textContent="Decision saved locally. Export to retain it."}catch(e){$("review-status").textContent=e.message}};
 $("seek").onclick=()=>{const i=activeIncident();if(i)seek(i.start_s)};
 $("export").onclick=()=>{const data=api.exportPacket(sessions,policy,policyHash,decisions,new Date().toISOString(),manual,aliases);const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="snowfield-review-packet.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$("import-status").textContent="Review packet prepared locally; no media or network transmission."};
 try{if(root.reports.length){const m=loadReports(root.reports);$("import-status").textContent=m.added+" embedded recorded sessions loaded for local review."}else{renderSummary();renderSessions();renderQueue()}}catch(e){$("import-status").textContent="Embedded evidence refused: "+e.message}
})();
