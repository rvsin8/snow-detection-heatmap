/* Offline evidence replay. Time selection is the preceding measured frame,
   never future interpolation or silently holding across missing coverage. */
(function(root,factory){
 const api=factory();
 if(typeof module!=="undefined")module.exports=api;
 else root.SnowReplay=api;
})(typeof globalThis!=="undefined"?globalThis:this,function(){
 function frameAt(rows,t,fps){
  if(!rows.length||!Number.isFinite(t)||t<rows[0].time_s||t>rows[rows.length-1].time_s+1/fps)return null;
  let lo=0,hi=rows.length-1;
  while(lo<hi){let mid=Math.ceil((lo+hi)/2);if(rows[mid].time_s<=t)lo=mid;else hi=mid-1}
  const row=rows[lo];return t-row.time_s>Math.max(2/fps,.12)?null:row;
 }
 function intervalLabel(r){
  if(!r||!r.visibility_interval_m)return "Unknown";
  const [lo,hi]=r.visibility_interval_m;return hi===null?"≥ "+lo+" m":lo+"–"+hi+" m";
 }
 function segments(rows,fps){
  const result=[];let current=[];
  for(const r of rows){
   if(!r.valid||r.snow_proxy_pct===null){if(current.length)result.push(current);current=[];continue}
   if(current.length&&r.time_s-current.at(-1).time_s>Math.max(2/fps,.12)){result.push(current);current=[]}
   current.push([r.time_s,r.snow_proxy_pct]);
  }
  if(current.length)result.push(current);return result;
 }
 return {frameAt,intervalLabel,segments}
});
