const assert=require("node:assert/strict"),test=require("node:test"),fs=require("node:fs"),crypto=require("node:crypto");
const ops=require("./ops.js"),policy=require("./ops-policy.json");
const policyHash=crypto.createHash("sha256").update(fs.readFileSync(__dirname+"/ops-policy.json")).digest("hex");
const h=x=>String(x).repeat(64);
function report(values,{times,clip="fixture",proxyOffset=0}={}){
 const rows=values.map((v,i)=>({frame:i,time_s:times?.[i]??i,frame_sha256:h((i%10).toString()),valid:v!==null,snow_proxy_pct:v===null?null:v+proxyOffset,visibility_interval_m:null,visibility_status:"no surveyed calibration",crossings:[]}));
 return {schema_version:1,manifest_sha256:h("a"),protocol_sha256:h("b"),results:{candidate:{clips:[{id:clip,media_sha256:h("c"),media_filename:"fixture.mp4",fps_metadata:1,frame_size:[320,240],frames:rows.length,condition:"unknown",kind:"synthetic",split:"synthetic",timestamp_policy:"explicit_cfr",rows}]}}}
}
const session=(v,o)=>ops.makeSessions(report(v,o))[0];
test("frozen policy bytes",{concurrency:false},()=>{assert.equal(policyHash,"a68e3101871e92ae603e2f40f9d05bb2625e39109c1d1777c07484a0f6f8b9cf");assert.equal(ops.validatePolicy(policy),policy)});
test("isolated high spike cannot open incident",()=>assert.equal(ops.analyze(session([0,.4,0,.4,0]),policy).incidents.length,0));
test("high hold opens then low hold closes at first confirmed low frame",()=>{
 const a=ops.analyze(session([.4,.4,.2,.09,.08,.07,.4]),policy);
 assert.equal(a.incidents.length,1);const i=a.incidents[0];assert.equal(i.kind,"visual-activity");assert.equal(i.start_s,0);assert.equal(i.end_s,3);assert.equal(i.first_frame,0);assert.equal(i.last_frame,2);assert.equal(i.peak_proxy_pct,.4);
});
test("hysteresis merges brief low values, a later sustained low splits incidents",()=>{
 const rows=[.4,.4,.03,.05,.4,.4,.03,.04,.05,.4,.4];
 const a=ops.analyze(session(rows),policy);
 assert.deepEqual(a.incidents.map(i=>[i.start_s,i.end_s,i.open_at_record_end]),[[0,6,false],[9,11,true]]);
});
test("coverage gap resets activity; no backfilling across missing interval",()=>{
 const s=session([.4,.4,.4,.4],{times:[0,1,10,11]});
 const a=ops.analyze(s,policy);
 assert.deepEqual(a.incidents.map(i=>[i.kind,i.start_s,i.end_s]),[["visual-activity",0,2],["evidence-gap",2,10],["visual-activity",10,12]]);
 assert.equal(a.valid_coverage_fraction,4/12);assert.equal(ops.frameAt(s,5,policy),null);
});
test("contiguous invalid observations deduplicate into one gap",()=>{
 const a=ops.analyze(session([0,null,null,null,.4,.4]),policy);
 assert.deepEqual(a.incidents.map(i=>[i.kind,i.start_s,i.end_s]),[["evidence-gap",1,4],["visual-activity",4,6]]);
 assert.equal(a.calibrated_frame_count,0);assert.equal(a.calibration_status,"No calibrated landmark interval");
});
test("unknown or out-of-range proxy withheld instead of interpolated",()=>{
 const s=session([0,101,-1,0]);assert.equal(s.rows[1].valid,false);assert.equal(s.rows[2].valid,false);
 assert.equal(ops.analyze(s,policy).incidents[0].kind,"evidence-gap");
});
test("invalid frame digest, monotonic time and geometry reject malformed report",()=>{
 let r=report([.2,.2],{times:[1,1]});assert.throws(()=>ops.makeSessions(r),/out-of-order/);
 r=report([.2,.2]);r.results.candidate.clips[0].rows[0].frame_sha256="invalid";assert.throws(()=>ops.makeSessions(r),/frame record/);
 r=report([.2,.2]);r.results.candidate.clips[0].frame_size=[0,240];assert.throws(()=>ops.makeSessions(r),/geometry/);
});
test("reimport dedup and conflicting immutable evidence refusal",()=>{
 const a=session([.3,.4]);const b=session([.3,.4]);
 assert.equal(ops.mergeSessions([a],[b]).duplicates,1);assert.equal(ops.mergeSessions([a],[b]).sessions.length,1);
 assert.throws(()=>ops.mergeSessions([a],[session([.3,.5])]),/Conflicting/);
});
test("human disposition requires note unless inspection pending; export/restore exact evidence",()=>{
 const s=session([.4,.4,.4]);const incident=ops.analyze(s,policy).incidents[0];const at="2026-01-01T00:00:00Z";
 assert.throws(()=>ops.decision("reviewed-no-action","","",at),/note/);
 const d=ops.decision("non-weather-motion","Synthetic test only","operator",at);
 const packet=ops.exportPacket([s],policy,policyHash,{[incident.id]:d},at);
 assert.equal(packet.sessions[0].incidents[0].review.state,"non-weather-motion");
 assert.equal(ops.restore(packet,[s],policy,policyHash).decisions[incident.id].note,"Synthetic test only");
 packet.sessions[0].incidents[0].start_s=1;
 assert.equal(ops.restore(packet,[s],policy,policyHash).ignored,1);
});
test("manual review checkpoint preserves exact frame and aliases even without automatic alert",()=>{
 const s=session([0,0,0]);const at="2026-01-01T00:00:00Z";
 assert.equal(ops.analyze(s,policy).incidents.length,0);
 const manual=ops.manualCheckpoint(s,1.1,policy,"Manual test evidence");
 assert.equal(manual.start_s,1);assert.equal(manual.first_frame,1);assert.equal(manual.kind,"manual-checkpoint");
 assert.equal(ops.sessionIncidents(s,policy,[manual,manual]).incidents.length,1);
 const packet=ops.exportPacket([s],policy,policyHash,{},at,[manual],{[s.key]:ops.siteAlias("Test property","Driveway")});
 const restored=ops.restore(packet,[s],policy,policyHash);
 assert.equal(restored.manual.length,1);assert.equal(restored.aliases[s.key].camera,"Driveway");
 assert.throws(()=>ops.manualCheckpoint(s,10,policy,"outside"),/No recorded frame/);
});
test("manual-weather-check disposition stays pending; duplicate packet incident is refused",()=>{
 assert.equal(ops.isPending("potential-weather-manual-check"),true);assert.equal(ops.isPending("reviewed-no-action"),false);
 const s=session([.4,.4]),at="2026-01-01T00:00:00Z",packet=ops.exportPacket([s],policy,policyHash,{},at);
 packet.sessions[0].incidents.push(packet.sessions[0].incidents[0]);
 assert.throws(()=>ops.restore(packet,[s],policy,policyHash),/Duplicate or malformed packet incident/);
});
if(process.env.SNOWFIELD_REAL_REPORT)test("actual recorded output product queue and round-trip, no training/evaluation claim",()=>{
 const raw=JSON.parse(fs.readFileSync(process.env.SNOWFIELD_REAL_REPORT));
 const sessions=ops.makeSessions(raw),analysis=sessions.map(s=>({clip:s.record_id,analysis:ops.analyze(s,policy)}));
 const incidents=analysis.flatMap(x=>x.analysis.incidents);assert.equal(sessions.length,8);
 assert.equal(ops.mergeSessions(sessions,ops.makeSessions(raw)).duplicates,8);
 assert.equal(incidents.length,new Set(incidents.map(i=>i.id)).size);
 const at="2026-01-01T00:00:00Z";const decisions={};
 for(const i of incidents)decisions[i.id]=ops.decision("needs-inspection","Product test fixture only","",at);
 const packet=ops.exportPacket(sessions,policy,policyHash,decisions,at);
 assert.equal(Object.keys(ops.restore(packet,sessions,policy,policyHash).decisions).length,incidents.length);
 for(const {clip,analysis:a} of analysis)console.log(JSON.stringify({clip,activity:a.incidents.filter(i=>i.kind==="visual-activity").length,gaps:a.incidents.filter(i=>i.kind==="evidence-gap").length,coverage:a.valid_coverage_fraction,calibrated:a.calibrated_frame_count}));
});
