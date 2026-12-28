/* DOM/event fixture using actual loopback service HTTP endpoints.
   Not graphical rendering, real browser decoding, or mobile QA. */
const assert=require("node:assert/strict"),vm=require("node:vm");
const url=process.argv[2];if(!url||!url.startsWith("http://127.0.0.1:"))throw Error("explicit loopback service URL required");
const wait=async(fn,timeout=10000)=>{const end=Date.now()+timeout;while(Date.now()<end){if(await fn())return;await new Promise(r=>setTimeout(r,80))}throw Error("controller wait expired")};
(async()=>{
 const html=await (await fetch(url+"/")).text(),script=await (await fetch(url+"/app.js")).text();
 const elements=new Map(),blobs=new Map(),timers=[];
 class E{
  constructor(tag="div"){this.tag=tag;this.children=[];this.dataset={};this.attrs={};this.hidden=true;this.value="";this.textContent="";this.className="";this.disabled=false;this.classList={add:()=>{},remove:()=>{},toggle:()=>{}}}
  append(...children){this.children.push(...children)}
  replaceChildren(...children){this.children=children}
  setAttribute(k,v){this.attrs[k]=v}
 }
 for(const m of html.matchAll(/id="([a-z-]+)"/g))elements.set(m[1],new E());
 const $=id=>elements.get(id);$("filter").value="pending";$("disposition").value="needs-inspection";
 const virtualURL={createObjectURL(blob){const id="blob:local-"+blobs.size+"-"+Date.now();blobs.set(id,blob);return id},revokeObjectURL(id){blobs.delete(id)}};
 function localFetch(path,opts={}){const headers={...opts.headers};if(opts.method==="POST")headers.Origin=url;return fetch(url+path,{...opts,headers})}
 const context=vm.createContext({document:{getElementById:$,createElement:t=>new E(t)},URL:virtualURL,fetch:localFetch,setInterval:(fn,ms)=>{const t=setInterval(fn,ms);timers.push(t);return t},console});
 try{
  vm.runInContext(script,context);
  await wait(()=>$("service").textContent==="Local service online"&&$("health").textContent==="CURRENT"&&$("preview").hidden===false);
  assert.match($("title").textContent,/QA site/);assert.match(html,/Surveyed landmark calibration not provided/);
  assert.ok(blobs.get($("preview").src).size>0);
  // Actual same-origin HTTP checkpoint and operator review triggered via UI handler.
  let ok=false;
  for(let tries=0;tries<10&&!ok;tries++){
   await wait(()=>$("health").textContent==="CURRENT"&&!$("capture").disabled);
   $("manual-note").value="Actual UI-controller QA only";
   await $("capture").onclick();
   ok=/Latest-frame reference captured/.test($("manual-status").textContent);
   if(!ok)await new Promise(r=>setTimeout(r,600));
  }
  assert.ok(ok,"UI checkpoint not saved");assert.equal($("review").hidden,false);
  $("disposition").value="reviewed-no-action";$("note").value="Actual UI-controller QA only, not a customer review";$("reviewer").value="QA";
  await $("save").onclick();assert.match($("review-status").textContent,/saved/);
  const packet=await (await fetch(url+"/api/export")).json();
  assert.ok(packet.cameras.some(c=>c.incidents.some(i=>i.review.note==="Actual UI-controller QA only, not a customer review")));
  console.log("Actual served UI controller: current receipt, decoded JPEG Blob, local checkpoint and operator decision persisted via HTTP; no graphical rendering.");
 }finally{for(const t of timers)clearInterval(t)}
})().catch(e=>{console.error(e.message);process.exitCode=1});
