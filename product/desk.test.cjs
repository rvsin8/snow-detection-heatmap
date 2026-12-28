const assert=require("node:assert/strict"),test=require("node:test"),fs=require("node:fs"),vm=require("node:vm"),{webcrypto}=require("node:crypto"),{execFileSync}=require("node:child_process");
const policy=require("./ops-policy.json");
const source=process.env.SNOWFIELD_DESK_HTML;
function buildFixture(){
 const os=require("node:os"),path=require("node:path"),dir=fs.mkdtempSync(path.join(os.tmpdir(),"snowfield-ui-")),report=path.join(dir,"r.json"),out=path.join(dir,"view.html"),h=x=>x.repeat(64);
 const rows=[0,1,2,3,4,5].map(i=>({frame:i,time_s:i,frame_sha256:h(String(i)),valid:i!==2,snow_proxy_pct:i===2?null:.5,visibility_interval_m:null,visibility_status:"no surveyed calibration",crossings:[]}));
 fs.writeFileSync(report,JSON.stringify({schema_version:1,manifest_sha256:h("a"),protocol_sha256:h("b"),results:{candidate:{clips:[{id:"ui-fixture",media_sha256:h("c"),fps_metadata:1,frames:rows.length,frame_size:[320,240],kind:"synthetic",split:"synthetic",condition:"unknown",timestamp_policy:"explicit_cfr",rows}]}}}));
 execFileSync("python3",[__dirname+"/build_desk.py",out,"--report",report]);const html=fs.readFileSync(out,"utf8");fs.rmSync(dir,{recursive:true});return html;
}
const html=source?fs.readFileSync(source,"utf8"):buildFixture();
function environment(){
 const embedded=html.match(/<script type="application\/json" id="embedded">([\s\S]*?)<\/script>/)[1];
 const script=html.match(/<script>([\s\S]*?)<\/script>\s*<script>([\s\S]*?)<\/script>/);
 const elements=new Map(),exports=[];let objectCount=0;
 class Element{
  constructor(tag="div"){this.tag=tag;this.children=[];this.attrs={};this.dataset={};this.value="";this.textContent="";this.files=[];this.classes=new Set();this.classList={add:x=>this.classes.add(x),remove:x=>this.classes.delete(x),toggle:(x,b)=>b?this.classes.add(x):this.classes.delete(x)}}
  append(...items){for(const e of items){e.parent=this;this.children.push(e)}}
  replaceChildren(...items){this.children=[];this.append(...items)}
  setAttribute(k,v){this.attrs[k]=v;if(k==="id")elements.set(v,this)}
  removeAttribute(k){delete this.attrs[k];delete this[k]}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(x=>x!==this)}
  querySelectorAll(query){const keys=query.split(",").map(x=>x.replace(".",""));return this.children.filter(e=>keys.some(k=>(e.attrs.class??e.className??"").split(" ").includes(k)))}
  pause(){} load(){} click(){if(this.onclick)this.onclick();if(this.download)exports.push(this.href)}
 }
 for(const m of html.matchAll(/id="([a-z-]+)"/g))elements.set(m[1],new Element());
 const get=id=>elements.get(id)??null;
 get("embedded").textContent=embedded;get("filter").value="all";get("disposition").value="needs-inspection";
 const blobs=new Map();const URL={createObjectURL(blob){const u="blob:fixture-"+(++objectCount);blobs.set(u,blob);return u},revokeObjectURL(){}};
 const document={getElementById:get,createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)};
 const context=vm.createContext({document,URL,Blob,crypto:webcrypto,TextDecoder,Uint8Array,Date,setTimeout:fn=>fn(),console});context.globalThis=context;
 vm.runInContext(script[1],context);vm.runInContext(script[2],context);
 return {get,exports,blobs,embedded:JSON.parse(embedded)};
}
const helper=b=>({size:b.length,arrayBuffer:async()=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)});
test("generated desk controller loads evidence, selects queue, labels site, creates manual checkpoint and round-trips decision packet",async()=>{
 const e=environment(),$=e.get,n=opsCount(e.embedded);
 assert.equal($("session-total").textContent,String(n));assert.ok($("session-list").children.length===n);
 assert.ok($("queue").children.length>0);
 $("queue").children[0].onclick();$("site").value="Operator test site";$("camera").value="Test camera";$("save-alias").onclick();
 assert.match($("clip-title").textContent,/Operator test site/);
 $("time").value=$("time").min;$("time").oninput();$("manual-note").value="Synthetic operator action for UI test only";$("manual-add").onclick();
 assert.match($("manual-status").textContent,/created/);
 $("disposition").value="camera-or-data-issue";$("note").value="UI test; not an actual operator."; $("reviewer").value="Test";$("save-review").onclick();
 assert.match($("review-status").textContent,/saved/);
 $("export").onclick();
 const packet=JSON.parse(await e.blobs.get(e.exports.at(-1)).text());
 assert.ok(packet.sessions.some(s=>s.site_camera_alias.site==="Operator test site"));
 assert.ok(packet.sessions.some(s=>s.incidents.some(i=>i.kind==="manual-checkpoint"&&i.review.note.includes("UI test"))));
 const second=environment();second.get("restore-file").files=[helper(Buffer.from(JSON.stringify(packet)))];await second.get("restore-file").onchange();
 assert.match(second.get("import-status").textContent,/1 decisions restored/);
 assert.ok(second.get("queue").children.length>e.get("queue").children.length-1);
});
function opsCount(p){return p.reports.reduce((n,r)=>n+(r.results.candidate??Object.values(r.results)[0]).clips.length,0)}
test("exact duplicate imports do not duplicate session or incidents; malformed bytes refused",async()=>{
 const e=environment(),$=e.get;const before=$("queue").children.length,n=$("session-total").textContent;
 $("report-file").files=[helper(Buffer.from(JSON.stringify(e.embedded.reports[0])))];await $("report-file").onchange();
 assert.equal($("session-total").textContent,n);assert.equal($("queue").children.length,before);assert.match($("import-status").textContent,/identical sessions skipped/);
 $("report-file").files=[helper(Buffer.from("{invalid json"))];await $("report-file").onchange();
 assert.match($("import-status").textContent,/Import refused/);
});
test("media mismatch refused without playback",async()=>{
 const e=environment(),$=e.get;$("media-file").files=[helper(Buffer.from("wrong bytes"))];await $("media-file").onchange();
 assert.match($("media-status").textContent,/mismatch/);assert.equal($("video").src,undefined);
});
if(process.env.SNOWFIELD_MEDIA_FILE)test("actual matching local source bytes activate replay in controller",async()=>{
 const e=environment(),$=e.get,media=fs.readFileSync(process.env.SNOWFIELD_MEDIA_FILE);
 $("media-file").files=[helper(media)];await $("media-file").onchange();
 assert.match($("media-status").textContent,/bytes match SHA-256/);assert.match($("video").src,/^blob:/);
});
