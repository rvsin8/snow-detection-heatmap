/* Inspect generated desk's embedded records without opening media or training. */
const fs=require("node:fs"),assert=require("node:assert/strict"),ops=require("./ops.js");
const html=fs.readFileSync(process.argv[2],"utf8"),payload=JSON.parse(html.match(/<script type="application\/json" id="embedded">([\s\S]*?)<\/script>/)[1]);
const sessions=payload.reports.flatMap(r=>ops.makeSessions(r));
if(!sessions.length)throw Error("No embedded evidence");
const items=sessions.map(s=>{const a=ops.analyze(s,payload.policy);return {clip:s.record_id,frames:s.rows.length,coverage_fraction:a.valid_coverage_fraction,calibrated_frames:a.calibrated_frame_count,activity_review_items:a.incidents.filter(i=>i.kind==="visual-activity").length,coverage_review_items:a.incidents.filter(i=>i.kind==="evidence-gap").length}});
const merge=ops.mergeSessions(sessions,sessions);assert.equal(merge.sessions.length,sessions.length);assert.equal(merge.duplicates,sessions.length);
const siteAlias=ops.siteAlias("QA alias only","Test camera"),first=sessions[0],manual=ops.manualCheckpoint(first,first.rows[0].time_s,payload.policy,"Synthetic QA operator input");
const at="2026-01-01T00:00:00Z",decision=ops.decision("needs-inspection","QA only","",at);
const packet=ops.exportPacket(sessions,payload.policy,payload.policy_sha256,{[manual.id]:decision},at,[manual],{[first.key]:siteAlias});
const restored=ops.restore(packet,sessions,payload.policy,payload.policy_sha256);assert.equal(restored.manual.length,1);assert.equal(restored.decisions[manual.id].note,"QA only");assert.equal(restored.aliases[first.key].site,"QA alias only");
const result={schema_version:1,note:"Product queue workflow on pre-existing recorded outputs, not a weather measurement accuracy test or model training. Original provisional-license London session excluded. QA operator aliases and notes are invented test values, not actual customers or service records.",policy_sha256:payload.policy_sha256,report_sources:payload.reports.map(r=>({manifest_sha256:r.manifest_sha256,protocol_sha256:r.protocol_sha256,report_bytes_sha256:r.report_bytes_sha256,scope:r.report_transfer_scope})),
 sessions:items.length,frames:items.reduce((n,i)=>n+i.frames,0),duplicate_reimports_skipped:merge.duplicates,activity_review_items:items.reduce((n,i)=>n+i.activity_review_items,0),coverage_review_items:items.reduce((n,i)=>n+i.coverage_review_items,0),calibrated_frames:items.reduce((n,i)=>n+i.calibrated_frames,0),manual_checkpoint_roundtrip:"passed",items};
const text=JSON.stringify(result,null,2)+"\n";if(process.argv[3])fs.writeFileSync(process.argv[3],text);else process.stdout.write(text);
