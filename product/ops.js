/* Snowfield Operations: deterministic local review queue, not a safety alarm. */
(function(root,factory){
 const api=factory();
 if(typeof module!=="undefined")module.exports=api;
 else root.SnowfieldOps=api;
})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const HASH=/^[0-9a-f]{64}$/i;
 const STATES=["needs-inspection","non-weather-motion","camera-or-data-issue","reviewed-no-action","potential-weather-manual-check"];
 const finite=x=>typeof x==="number"&&Number.isFinite(x);
 const hash=x=>typeof x==="string"&&HASH.test(x);
 const fail=message=>{throw new Error(message)};
 function validatePolicy(p){
  if(!p||p.policy_id!=="snowfield-review-v1"||p.schema_version!==1)fail("Unknown queue policy");
  if(!finite(p.activity_on_pct)||!finite(p.activity_off_pct)||p.activity_off_pct<0||p.activity_on_pct<=p.activity_off_pct||p.activity_on_pct>100)fail("Invalid hysteresis policy");
  for(const k of ["activity_on_s","activity_off_s","coverage_gap_s","maximum_adjacent_nominal_frames","minimum_gap_detection_s"])if(!finite(p[k])||p[k]<=0)fail("Invalid policy duration: "+k);
  return p;
 }
 function makeSessions(report,selectedEngine){
  if(!report||report.schema_version!==1||!hash(report.manifest_sha256)||!hash(report.protocol_sha256)||!report.results||typeof report.results!=="object")fail("A version-1 Snowfield evidence report with manifest/protocol hashes is required");
  const keys=Object.keys(report.results);
  const engine=selectedEngine??(keys.includes("candidate")?"candidate":keys[0]);
  if(!["baseline","candidate","guarded"].includes(engine))fail("Unsupported detector");
  const clips=report.results[engine]?.clips;
  if(!Array.isArray(clips)||!clips.length)fail("No recorded clips for "+engine);
  if(clips.length>100||clips.reduce((n,c)=>n+(Array.isArray(c?.rows)?c.rows.length:0),0)>250000)fail("Local report limit exceeded");
  const ids=new Set();
  return clips.map(c=>{
   if(!c||typeof c.id!=="string"||!c.id||ids.has(c.id)||!hash(c.media_sha256))fail("Duplicate/malformed clip ID or media digest");
   ids.add(c.id);
   if(!finite(c.fps_metadata)||c.fps_metadata<=0||c.fps_metadata>1000||!Array.isArray(c.rows)||c.rows.length===0||c.rows.length!==c.frames)fail("Missing FPS or frame coverage");
   if(!["media_pts","explicit_cfr"].includes(c.timestamp_policy))fail("Unknown evidence time policy");
   if(!Array.isArray(c.frame_size)||c.frame_size.length!==2||!c.frame_size.every(v=>Number.isSafeInteger(v)&&v>0))fail("Missing frame geometry");
   let prev=-1,lastFrame=-1;
   const rows=c.rows.map(r=>{
    if(!r||!finite(r.time_s)||r.time_s<0||r.time_s<=prev||!Number.isSafeInteger(r.frame)||r.frame<0||r.frame<=lastFrame||!hash(r.frame_sha256))fail("Invalid or out-of-order frame record in "+c.id);
    prev=r.time_s;lastFrame=r.frame;
    const valid=r.valid===true&&finite(r.snow_proxy_pct)&&r.snow_proxy_pct>=0&&r.snow_proxy_pct<=100;
    const interval=r.visibility_interval_m;
    const measured=Array.isArray(interval)&&interval.length===2&&finite(interval[0])&&interval[0]>=0&&(interval[1]===null||finite(interval[1])&&interval[1]>interval[0])&&r.visibility_status==="surveyed contrast interval";
    return {time_s:r.time_s,frame:r.frame,frame_sha256:r.frame_sha256.toLowerCase(),proxy_pct:valid?r.snow_proxy_pct:null,
      valid,invalid_reason:valid?null:r.snow_status??"Invalid or absent image measurement",visibility_interval_m:measured?interval.slice():null,
      visibility_status:measured?"surveyed contrast interval":r.visibility_status??"No calibrated interval",
      crossing_count:Array.isArray(r.crossings)?r.crossings.length:0};
   });
   const key=JSON.stringify([report.protocol_sha256,report.manifest_sha256,engine,c.id,c.media_sha256]);
   const metadata={key,record_id:c.id,media_sha256:c.media_sha256,manifest_sha256:report.manifest_sha256,
     protocol_sha256:report.protocol_sha256,engine,kind:c.kind==="real"?"real":c.kind==="synthetic"?"synthetic":"undeclared",
     split:String(c.split??"unknown"),source_url:String(c.source_url??""),license:String(c.license??""),
     source_condition:String(c.condition??"unknown"),filename:String(c.media_filename??""),label_basis:String(c.label_basis??""),
     fps:c.fps_metadata,frame_size:c.frame_size.slice(),time_policy:c.timestamp_policy,
     report_bytes_sha256:hash(report.report_bytes_sha256)?report.report_bytes_sha256:null,
     report_transfer_scope:String(report.report_transfer_scope??"Imported report; original measurement authorship unverified"),
     report_authenticated:false};
   const {report_bytes_sha256,report_transfer_scope,...stable}=metadata;
   const fingerprint=JSON.stringify({metadata:stable,rows});
   return {...metadata,rows,fingerprint};
  })
 }
 function mergeSessions(existing,added){
  const map=new Map(existing.map(s=>[s.key,s]));let duplicates=0;
  for(const s of added){
   const old=map.get(s.key);
   if(old){if(old.fingerprint!==s.fingerprint)fail("Conflicting evidence for the same immutable session key");duplicates++;continue}
   map.set(s.key,s);
  }
  return {sessions:[...map.values()],duplicates,added:added.length-duplicates};
 }
 function intervals(session,policy){
  validatePolicy(policy);
  const rows=session.rows,nom=1/session.fps,max=Math.max(policy.maximum_adjacent_nominal_frames*nom,policy.minimum_gap_detection_s),out=[];
  for(let i=0;i<rows.length;i++){
   const r=rows[i],next=rows[i+1],gap=next&&next.time_s-r.time_s>max;
   const end=next&&!gap?next.time_s:r.time_s+nom;
   out.push({start:r.time_s,end,valid:r.valid,value:r.proxy_pct,row:r,reason:r.invalid_reason});
   if(gap&&end<next.time_s)out.push({start:end,end:next.time_s,valid:false,value:null,row:null,reason:"Timestamp gap"});
  }
  return out;
 }
 function incident(s,p,kind,start,end,reason,first,last,peak,tail=false){
  const id=JSON.stringify([s.key,p.policy_id,kind,start,first?.frame??null]);
  return {id,session_key:s.key,kind,start_s:start,end_s:end,duration_s:end-start,reason,
    first_frame:first?.frame??null,first_frame_sha256:first?.frame_sha256??null,
    last_frame:last?.frame??null,last_frame_sha256:last?.frame_sha256??null,
    peak_proxy_pct:peak,open_at_record_end:tail};
 }
 function analyze(session,policy){
  const spans=intervals(session,policy),events=[];
  let highStart=null,first=null,last=null,peak=0,lowStart=null,active=false;
  const clear=()=>{highStart=null;first=null;last=null;peak=0;lowStart=null;active=false};
  function close(end,reason,tail=false){
   if(active)events.push(incident(session,policy,"visual-activity",highStart,end,reason,first,last,peak,tail));
   clear();
  }
  let invalidStart=null,invalidEnd=null,invalidFirst=null,invalidLast=null,reasons=new Set();
  function flushInvalid(){
   if(invalidStart!==null&&invalidEnd-invalidStart+1e-8>=policy.coverage_gap_s){
    events.push(incident(session,policy,"evidence-gap",invalidStart,invalidEnd,[...reasons].sort().join("; "),invalidFirst,invalidLast,null,invalidEnd===spans.at(-1).end));
   }
   invalidStart=null;invalidEnd=null;invalidFirst=null;invalidLast=null;reasons=new Set();
  }
  for(const z of spans){
   if(!z.valid){
    close(z.start,"Evidence gap interrupted measurement");
    if(invalidStart===null){invalidStart=z.start;invalidFirst=z.row}
    invalidEnd=z.end;invalidLast=z.row??invalidLast;reasons.add(z.reason??"Unavailable frame");
    continue;
   }
   flushInvalid();
   if(!active){
    if(z.value>=policy.activity_on_pct){
     if(highStart===null){highStart=z.start;first=z.row;peak=z.value}
     last=z.row;peak=Math.max(peak,z.value);
     if(z.end-highStart+1e-8>=policy.activity_on_s)active=true;
    }else clear();
    continue;
   }
   if(z.value<=policy.activity_off_pct){
    if(lowStart===null)lowStart=z.start;
    if(z.end-lowStart+1e-8>=policy.activity_off_s){close(lowStart,"Returned below review threshold");continue}
   }else{lowStart=null;last=z.row;peak=Math.max(peak,z.value)}
  }
  if(spans.length){flushInvalid();close(spans.at(-1).end,"Recording ended; no claim of live continuation",true)}
  const duration=spans.at(-1).end-spans[0].start,validDuration=spans.filter(x=>x.valid).reduce((n,x)=>n+x.end-x.start,0);
  const calibrated=session.rows.filter(r=>r.visibility_interval_m!==null).length;
  return {incidents:events.sort((a,b)=>a.start_s-b.start_s||a.kind.localeCompare(b.kind)),
    recorded_duration_s:duration,valid_coverage_fraction:validDuration/duration,calibrated_frame_count:calibrated,
    calibration_status:calibrated===0?"No calibrated landmark interval":calibrated===session.rows.length?"Recorded surveyed contrast intervals":"Partial recorded surveyed contrast intervals"};
 }
 function frameAt(s,t,policy){
  const rows=s.rows;if(!finite(t)||!rows.length||t<rows[0].time_s)return null;
  let lo=0,hi=rows.length-1;while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(rows[mid].time_s<=t)lo=mid;else hi=mid-1}
  const r=rows[lo],next=rows[lo+1],nom=1/s.fps,max=Math.max(policy.maximum_adjacent_nominal_frames*nom,policy.minimum_gap_detection_s);
  const limit=next&&next.time_s-r.time_s<=max?next.time_s:r.time_s+nom;
  return t<limit?r:null;
 }
 function isPending(state){return state==="needs-inspection"||state==="potential-weather-manual-check"}
 function decision(state,note,reviewer,at){
  if(!STATES.includes(state)||typeof note!=="string"||typeof reviewer!=="string"||note.length>2000||reviewer.length>120)fail("Invalid review decision");
  if(state!=="needs-inspection"&&!note.trim())fail("A review note is required before disposition");
  if(typeof at!=="string"||!/^\d{4}-\d\d-\d\dT.*Z$/.test(at)||!Number.isFinite(Date.parse(at)))fail("Review timestamp must be UTC");
  return {state,note:note.trim(),reviewer:reviewer.trim(),reviewed_at_utc:at};
 }
 function manualCheckpoint(s,t,policy,note){
  if(typeof note!=="string"||!note.trim()||note.length>2000)fail("Describe the manual review checkpoint");
  const r=frameAt(s,t,policy);if(!r)fail("No recorded frame at the selected time");
  return incident(s,policy,"manual-checkpoint",r.time_s,r.time_s,"Operator checkpoint: "+note.trim(),r,r,r.proxy_pct);
 }
 function sessionIncidents(s,policy,manual=[]){
  const a=analyze(s,policy),ms=manual.filter(i=>i.session_key===s.key);
  const ids=new Set(a.incidents.map(i=>i.id));
  for(const i of ms){if(!ids.has(i.id)){a.incidents.push(i);ids.add(i.id)}}
  a.incidents.sort((x,y)=>x.start_s-y.start_s||x.kind.localeCompare(y.kind));return a;
 }
 function siteAlias(site,camera){
  if(typeof site!=="string"||typeof camera!=="string"||site.length>120||camera.length>120)fail("Invalid site/camera alias");
  return {site:site.trim(),camera:camera.trim()};
 }
 function exportPacket(sessions,policy,policyHash,decisions,generatedAt,manual=[],aliases={}){
  if(!hash(policyHash)||typeof generatedAt!=="string"||!Number.isFinite(Date.parse(generatedAt)))fail("Missing packet provenance");
  const entries=sessions.map(s=>{
    const a=sessionIncidents(s,policy,manual);
    const {rows,fingerprint,...provenance}=s;
    return {provenance,site_camera_alias:aliases[s.key]??{site:"",camera:""},coverage_fraction:a.valid_coverage_fraction,calibration_status:a.calibration_status,
      incidents:a.incidents.map(i=>({...i,review:decisions[i.id]??{state:"needs-inspection",note:"",reviewer:"",reviewed_at_utc:null}}))};
  });
  return {schema_version:1,packet_type:"snowfield-operator-review",generated_at_utc:generatedAt,policy,policy_sha256:policyHash,
    disclaimer:"Unsigned operator review packet and source-reported measurements. Media SHA-256 matching identifies local video bytes, not measurement authenticity. Not verified snowfall, road safety, proof of service, or automatic dispatch.",sessions:entries};
 }
 function restore(packet,sessions,policy,policyHash){
  if(packet?.schema_version!==1||packet.packet_type!=="snowfield-operator-review"||packet.policy_sha256!==policyHash||JSON.stringify(packet.policy)!==JSON.stringify(policy))fail("Unknown review packet/policy");
  if(!Array.isArray(packet.sessions)||packet.sessions.length>100)fail("Invalid packet session list");
  const known=new Map(sessions.map(s=>[s.key,s])),out={},aliases={},manual=[],seenSessions=new Set(),seenIncidents=new Set();let ignored=0;
  for(const e of packet.sessions){
   if(!e?.provenance||typeof e.provenance.key!=="string"||seenSessions.has(e.provenance.key)||!Array.isArray(e.incidents)||e.incidents.length>10000)fail("Duplicate or malformed packet session");
   seenSessions.add(e.provenance.key);
   for(const i of e.incidents){if(!i||typeof i.id!=="string"||seenIncidents.has(i.id))fail("Duplicate or malformed packet incident");seenIncidents.add(i.id)}
   const s=known.get(e.provenance?.key);
   if(!s||e.provenance?.media_sha256!==s.media_sha256||e.provenance?.manifest_sha256!==s.manifest_sha256){ignored+=(e.incidents??[]).length;continue}
   if(e.site_camera_alias){aliases[s.key]=siteAlias(e.site_camera_alias.site,e.site_camera_alias.camera)}
   const actual=new Map(analyze(s,policy).incidents.map(i=>[i.id,i]));
   for(const i of e.incidents??[]){
    let expected=actual.get(i.id);
    if(!expected&&i.kind==="manual-checkpoint"&&typeof i.reason==="string"&&i.reason.startsWith("Operator checkpoint: ")){
      const row=frameAt(s,i.start_s,policy);
      if(row&&row.time_s===i.start_s){
        const candidate=manualCheckpoint(s,i.start_s,policy,i.reason.slice("Operator checkpoint: ".length));
        if(candidate.id===i.id&&i.end_s===candidate.end_s&&i.first_frame_sha256===candidate.first_frame_sha256&&i.last_frame_sha256===candidate.last_frame_sha256){expected=candidate;manual.push(candidate);actual.set(i.id,candidate)}
      }
    }
    const r=i.review;
    if(!expected||i.start_s!==expected.start_s||i.end_s!==expected.end_s||i.first_frame_sha256!==expected.first_frame_sha256||i.last_frame_sha256!==expected.last_frame_sha256||!r?.reviewed_at_utc){ignored++;continue}
    out[i.id]=decision(r.state,r.note,r.reviewer,r.reviewed_at_utc);
   }
  }
  return {decisions:out,ignored,aliases,manual};
 }
 return {STATES,validatePolicy,makeSessions,mergeSessions,intervals,analyze,frameAt,isPending,decision,manualCheckpoint,sessionIncidents,siteAlias,exportPacket,restore};
});
