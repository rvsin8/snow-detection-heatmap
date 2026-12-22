const assert=require("node:assert/strict");
const test=require("node:test");
const {frameAt,segments,intervalLabel}=require("./replay.js");
const rows=[{time_s:0,valid:true,snow_proxy_pct:1},{time_s:.1,valid:true,snow_proxy_pct:2},{time_s:.2,valid:false,snow_proxy_pct:null},{time_s:.5,valid:true,snow_proxy_pct:3}];
test("preceding record only; never cross unobserved gap",()=>{assert.equal(frameAt(rows,.19,10),rows[1]);assert.equal(frameAt(rows,.3,10),rows[2]);assert.equal(frameAt(rows,.49,10),null);assert.equal(frameAt(rows,-.1,10),null);assert.equal(frameAt(rows,.61,10),null)});
test("withheld/gaps break trace",()=>assert.deepEqual(segments(rows,10),[[[0,1],[.1,2]],[[.5,3]]]));
test("unknown or interval rather than fictional visibility score",()=>{assert.equal(intervalLabel(null),"Unknown");assert.equal(intervalLabel({visibility_interval_m:[100,null]}),"≥ 100 m");assert.equal(intervalLabel({visibility_interval_m:[100,250]}),"100–250 m")});
