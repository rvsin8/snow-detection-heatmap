(function(){
 const $=id=>document.getElementById(id);
 let snapshot=null,selected=null,selectedIncident=null,csrf=null,previewUrl=null,incidentUrl=null,previewSeq=null,previewRequest=0,incidentRequest=0,busy=false;
 const labels={"visual-activity":"Sustained image activity","evidence-gap":"Evidence coverage gap","manual-checkpoint":"Manual checkpoint"};
 const pending=s=>s==="needs-inspection"||s==="potential-weather-manual-check";
 const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e};
 const source=()=>snapshot?.cameras.find(c=>c.id===selected);
 const incident=()=>snapshot?.cameras.flatMap(c=>c.incidents.map(i=>({...i,camera_id:c.id,site_alias:c.site_alias,camera_alias:c.camera_alias}))).find(i=>i.id===selectedIncident);
 const short=stamp=>stamp?stamp.replace("T"," ").replace("Z"," UTC"):"—";
 function clearPreview(){previewRequest++;if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=null;previewSeq=null;$("preview").hidden=true;$("preview-placeholder").hidden=false}
 function clearIncidentPreview(){incidentRequest++;if(incidentUrl)URL.revokeObjectURL(incidentUrl);incidentUrl=null;$("incident-preview").hidden=true}
 function selectCamera(id){
  if(selected!==id){selected=id;clearPreview()}
  renderCameras();renderSource();
 }
 function renderCameras(){
  $("cameras").replaceChildren(...(snapshot?.cameras??[]).map(c=>{
   const b=node("button",undefined,"camera-btn");b.type="button";b.dataset.health=c.health;b.setAttribute("aria-current",String(c.id===selected));
   b.append(node("b",c.site_alias+" / "+c.camera_alias),node("small",c.source_kind+" · "+c.health.toUpperCase()),node("small",c.last_seen_age_s===null?"No received frame":c.last_seen_age_s.toFixed(1)+" s since receipt"));
   b.onclick=()=>selectCamera(c.id);return b
  }));
 }
 async function loadPreview(c){
  const seq=c.last_frame_reference?.frame_sequence;if(!c.preview_available||seq===undefined){clearPreview();return}
  if(previewSeq===seq)return;
  const token=++previewRequest,id=c.id;
  try{
   const r=await fetch("/api/frame/"+encodeURIComponent(id)+"?sequence="+seq,{cache:"no-store"});
   if(!r.ok)return;
   const blob=await r.blob();if(token!==previewRequest||selected!==id)return;
   if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=URL.createObjectURL(blob);$("preview").src=previewUrl;$("preview").hidden=false;$("preview-placeholder").hidden=true;previewSeq=seq;
  }catch{}
 }
 function renderSource(){
  const c=source();if(!c)return;
  $("title").textContent=c.site_alias+" · "+c.camera_alias;
  $("source-label").textContent=c.source_kind==="file"?"Paced recording source — not a live camera":c.source_kind==="rtsp"?"Authorized RTSP source — receipt time only":"Explicit local device source — receipt time only";
  $("health").textContent=c.health.toUpperCase();$("health").className="health-badge "+c.health;
  $("last-seen").textContent=short(c.last_seen_utc);$("age").textContent=c.last_seen_age_s===null?"No frame received":c.last_seen_age_s.toFixed(2)+" s since received frame";
  const m=c.measurement;$("proxy").textContent=m?.valid?m.proxy_pct.toFixed(3)+"%":"Unavailable";
  $("proxy-status").textContent=m?.valid?"Image pixel proxy only":m?.measurement_reason??"No current measurement";
  $("attempts").textContent=c.capture_attempts+" / "+c.frames_received;$("source-message").textContent=c.source_message;
  $("preview-badge").textContent=c.preview_available?(c.health==="current"?"LATEST AVAILABLE":"STALE / LAST FRAME"):"NO FRAME";
  $("preview-badge").className="badge "+(c.health==="stale"?"stale":"");
  $("preview-meta").textContent=c.last_frame_reference?"Last returned frame reference "+c.last_frame_reference.frame_sequence+" · "+short(c.last_frame_reference.received_at_utc)+" · JPEG SHA-256 "+c.last_frame_reference.jpeg_sha256:"No frame digest.";
  $("capture").disabled=c.health!=="current";
  const retain=snapshot.retention;
  $("retention").textContent="1 latest preview per camera; "+retain.per_camera_incidents+" retained cue cap, "+retain.closed_incident_and_preview_retention_s+" s closed-cue/preview TTL. Incident previews "+(retain.retain_incident_previews?"opted in: "+c.retained_incident_previews+" retained (max 16 / 8 MiB per camera)":"disabled by default")+". Evicted cues: "+c.expired_or_evicted_incidents+".";
  const p=snapshot.policy;$("policy-label").textContent="Configured review threshold (not model prediction): activity ≥ "+p.activity_on_pct+"% for "+p.activity_on_s+" s; close ≤ "+p.activity_off_pct+"% for "+p.activity_off_s+" s; unavailable ≥ "+p.coverage_gap_s+" s. Policy SHA-256 "+snapshot.policy_sha256;
  loadPreview(c);
 }
 function renderQueue(){
  let q=(snapshot?.cameras??[]).flatMap(c=>c.incidents.map(i=>({...i,camera_id:c.id,site_alias:c.site_alias,camera_alias:c.camera_alias}))).sort((a,b)=>b.created_at_utc.localeCompare(a.created_at_utc));
  $("review-count").textContent=q.filter(i=>pending(i.review.state)).length+" pending";
  const filter=$("filter").value;if(filter==="pending")q=q.filter(i=>pending(i.review.state));else if(filter!=="all")q=q.filter(i=>i.kind===filter);
  $("queue").replaceChildren(...q.map(i=>{
   const b=node("button",undefined,"incident");b.type="button";b.dataset.kind=i.kind;b.setAttribute("aria-current",String(i.id===selectedIncident));
   b.append(node("small",i.site_alias+" / "+i.camera_alias),node("b",labels[i.kind]),node("small",short(i.started_at_utc)),node("span",i.review.state.replaceAll("-"," "),"badge"));
   b.onclick=()=>{selectedIncident=i.id;selectCamera(i.camera_id);renderQueue();renderReview(true)};return b
  }));
  $("queue-empty").hidden=q.length>0;
  if(selectedIncident&&!incident()){$("review").hidden=true;clearIncidentPreview();selectedIncident=null}
 }
 async function loadIncidentPreview(i){
  clearIncidentPreview();const token=incidentRequest;
  if(!i.preview_available){$("incident-preview-label").textContent="No retained preview; use digest and source-camera records if separately retained.";return}
  $("incident-preview-label").textContent="Loading retained cue-creation preview…";
  try{const r=await fetch("/api/incident-frame/"+encodeURIComponent(i.camera_id)+"/"+encodeURIComponent(i.id),{cache:"no-store"});if(!r.ok)throw Error();const blob=await r.blob();if(token!==incidentRequest)return;incidentUrl=URL.createObjectURL(blob);$("incident-preview").src=incidentUrl;$("incident-preview").hidden=false;$("incident-preview-label").textContent=(i.preview_reference?.note??"Retained cue preview")+" · "+short(i.preview_reference?.received_at_utc)+" · "+(i.preview_reference?.health_at_attachment??"unknown");}
  catch{if(token===incidentRequest)$("incident-preview-label").textContent="Preview expired or unavailable."}
 }
 function renderReview(reset){
  const i=incident();$("review").hidden=!i;if(!i)return;
  $("review-title").textContent=labels[i.kind];$("review-context").textContent=i.reason+" · "+short(i.started_at_utc)+(i.closed_at_utc?" to "+short(i.closed_at_utc):" · cue remains open");
  $("review-digest").textContent=i.evidence?"Evidence receipt "+short(i.evidence.received_at_utc)+" · processed frame SHA-256 "+i.evidence.processed_frame_sha256:"No frame digest available for this cue.";
  if(!i.preview_available&&incidentUrl){clearIncidentPreview();$("incident-preview-label").textContent="Preview expired or unavailable."}
  if(reset){$("disposition").value=i.review.state;$("reviewer").value=i.review.reviewer;$("note").value=i.review.note;$("review-status").textContent=i.review.reviewed_at_utc?"Saved "+short(i.review.reviewed_at_utc):"No operator decision saved.";loadIncidentPreview(i)}
 }
 function disconnected(){
  $("service").textContent="Local service unavailable";$("service-light").className="lamp offline";
  clearPreview();clearIncidentPreview();$("health").textContent="UNKNOWN";$("health").className="health-badge stale";$("proxy").textContent="Unavailable";$("proxy-status").textContent="No current response from service";$("capture").disabled=true;$("save").disabled=true;$("preview-badge").textContent="STALE / DISCONNECTED";$("preview-badge").className="badge stale";
 }
 async function poll(){
  if(busy)return;busy=true;
  try{const r=await fetch("/api/status",{cache:"no-store"});if(!r.ok)throw Error();snapshot=await r.json();csrf=snapshot.csrf;$("service").textContent="Local service online";$("service-light").className="lamp online";$("save").disabled=false;
   if(!source()&&snapshot.cameras.length)selected=snapshot.cameras[0].id;
   renderCameras();renderSource();renderQueue();renderReview(false);
  }catch{disconnected()}finally{busy=false}
 }
 async function post(path,data){
  const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-Snowfield-CSRF":csrf??""},body:JSON.stringify(data)});
  const response=await r.json();if(!r.ok)throw Error(response.error??"Request refused");return response;
 }
 $("filter").onchange=renderQueue;
 $("capture").onclick=async()=>{let b=$("capture");b.disabled=true;try{const response=await post("/api/checkpoint",{camera_id:selected,note:$("manual-note").value});$("manual-note").value="";$("manual-status").textContent="Latest-frame reference captured; inspect retained preview if enabled.";selectedIncident=response.incident.id;const target=source();if(target&&!target.incidents.some(i=>i.id===selectedIncident))target.incidents.push(response.incident);renderQueue();renderReview(true);await poll()}catch(e){$("manual-status").textContent=e.message}finally{b.disabled=source()?.health!=="current"}};
 $("save").onclick=async()=>{const i=incident();if(!i)return;try{await post("/api/review",{camera_id:i.camera_id,incident_id:i.id,state:$("disposition").value,note:$("note").value,reviewer:$("reviewer").value});$("review-status").textContent="Unsigned local decision saved.";await poll()}catch(e){$("review-status").textContent=e.message}};
 poll();setInterval(poll,500);
})();
