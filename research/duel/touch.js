"use strict";
const cases = /* payload */;
const $=id=>document.getElementById(id);
const times=[0,3,7,10,20,30,40];
const names=["Original","Hold the previous angle","Yaw −11°","Yaw +11°","Yaw −24°","Yaw +24°",
  "Roll −1 · Yaw −19°","Roll +1 · Yaw +19°","Roll +1 · Yaw −19°","Roll −1 · Yaw +19°",
  "Pitch −6° · Yaw −15°","Pitch −6° · Yaw +15°","Pitch +6° · Yaw −15°","Pitch +6° · Yaw +15°",
  "Pitch −9°","Pitch +9°","Repeat original"];
let at=6;
function setup(){
  const id=Number.parseInt(location.hash.slice(1),10);
  const picked=cases.findIndex(c=>c.key===id);
  cases.forEach((c,i)=>$("case").add(new Option((i+1)+" · "+c.name,String(i))));
  names.forEach((name,i)=>{if(i)$("choice").add(new Option(name,String(i)));});
  $("case").selectedIndex=Math.max(0,picked);
  for (const [i,t] of times.entries()) {
    const b=document.createElement("button"); b.type="button"; b.textContent=(t/100).toFixed(2)+" s";
    b.onclick=()=>step(i); $("marks").append(b);
  }
  $("prev").onclick=()=>step(at-1);
  $("next").onclick=()=>step(at+1);
  $("restore").onclick=reset;
  $("case").onchange=reset;
  $("choice").onchange=render;
  document.addEventListener("keydown",e=>{
    if (e.target.matches("select, summary")||e.altKey||e.ctrlKey||e.metaKey)return;
    if (e.key==="ArrowLeft"||e.key==="ArrowRight") { step(at+(e.key==="ArrowLeft"?-1:1)); e.preventDefault(); }
  });
  reset();
}
function step(i){at=Math.max(0,Math.min(6,i));render();}
function reset(){
  $("choice").value=String(cases[$("case").selectedIndex].pick);
  step(6);
}
function space(points){
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const left=Math.min(...xs),right=Math.max(...xs),bottom=Math.min(...ys),top=Math.max(...ys);
  const scale=Math.min(442/Math.max(1800,right-left),282/Math.max(1600,top-bottom));
  const x=260-(right+left)*scale/2,y=171+(top+bottom)*scale/2;
  return {scale,x,y,point:p=>[x+scale*p[0],y-scale*p[1]]};
}
function track(c,k,t,f){
  const colors=["#10263f","#008675","#d04436"];
  let out='<svg class="plot" role="img" aria-label="Puck and both blade paths seen from above" viewBox="0 0 520 342">';
  const spacing=500*f.scale;
  for(let x=f.x%spacing;x<520;x+=spacing)out+='<path d="M'+x+' 0v342" stroke="#dfe7ee"/>';
  for(let y=f.y%spacing;y<342;y+=spacing)out+='<path d="M0 '+y+'h520" stroke="#dfe7ee"/>';
  const start=f.point([0,0]);
  out+='<circle cx="'+start[0]+'" cy="'+start[1]+'" r="14" fill="none" stroke="#8796a1" stroke-width="1.5" stroke-dasharray="3 3"/>';
  for(const id of [2,1,0]){
    const path=c.timeline[id][k].slice(0,t+1).map(f.point),color=colors[id];
    out+='<polyline points="'+path.map(p=>p.join(",")).join(" ")+'" fill="none" stroke="'+color+'" stroke-width="'+(id?3:4)+'" stroke-linejoin="round" stroke-opacity="0.75"/>';
    for(let j=0;j<path.length;j++){
      const [x,y]=path[j],last=j===t;
      const radius=last?(id===0?6:id===1?10:14):2.8;
      out+='<circle cx="'+x+'" cy="'+y+'" r="'+radius+'" stroke="'+(last&&id?color:"white")+'" stroke-width="'+(last&&id?3:1)+'" fill="'+(last&&id?"none":color)+'"/>';
    }
  }
  out+='<rect x="7" y="7" width="77" height="27" fill="white" rx="6"/><text x="46" y="26" text-anchor="middle" font-size="16" fill="#213a52">'+(times[t]/100).toFixed(2)+' s</text></svg>';
  return out;
}
function fields(c,k){
  const [mine,theirs,check,clear,last,other]=c.stats[k];
  const describe=clear?"Cleared away":check?"Check made":"";
  const end=last>other?"Our control":last+other===0?"Loose puck":other>last?"Rival control":"Split control";
  const gap=at>0?"Blade gap "+c.gap[k][at-1]+" cm":"Start";
  const state=(Math.max(last,other)<6&&last+other!==0)?"Contested finish":end;
  const figure=(label,time)=>'<div><span>'+label+'</span><b>'+(time/100).toFixed(2)+' s</b></div>';
  return '<div class="figures">'+figure("Our control",mine)+figure("Rival control",theirs)+figure("Loose",40-mine-theirs)+'</div>'+
  '<div class="details"><span>Last 0.10 s · '+state+'</span><span>'+gap+'</span><b>'+describe+'</b></div>';
}
function render(){
  const c=cases[$("case").selectedIndex],k=Number($("choice").value);
  const ids=[0,k];
  const extent=space(c.timeline.flatMap(z=>ids.flatMap(i=>z[i])));
  $("origin").textContent="Practice "+String(c.key).padStart(4,"0")+" · G"+String(c.game).padStart(3,"0")+" · "+(c.checking?"Defending":"Carrying");
  $("tag0").textContent="Trained wrist";
  $("tag1").textContent=names[k];
  $("heading").firstChild.textContent=k===16?"Original again":"Changed wrist";
  ids.forEach((id,i)=>{
    $("track"+i).innerHTML=track(c,id,at,extent);
    $("stats"+i).innerHTML=fields(c,id);
  });
  [...$("marks").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(at===i)));
  $("prev").disabled=at===0;
  $("next").disabled=at===6;
  const diff=c.timeline[0][k][at].map((v,i)=>v-c.timeline[0][0][at][i]);
  const cm=Math.hypot(...diff)/10;
  $("distance").textContent="At "+(times[at]/100).toFixed(2)+" s, the two puck positions are "+(cm<100?cm.toFixed(1)+" cm":(cm/100).toFixed(2)+" m")+" apart on the ice.";
  let table="<table><thead><tr><th>Run</th><th>Request</th><th>Roll</th><th>Pitch</th><th>Yaw</th></tr></thead><tbody>";
  ids.forEach((id,n)=>c.wrist[id].forEach((row,i)=>{
    table+="<tr><th>"+(n?(id===16?"Repeat":"Changed"):"Original")+"</th><td>"+(i+1)+"</td>"+row.map(v=>"<td>"+(v/100).toFixed(2)+"</td>").join("")+"</tr>";
  }));
  $("commands").innerHTML=table+"</tbody></table><p class='small'>The menu names each target in common-hand coordinates. This player's handedness is "+(c.hand>0?"+1":"−1")+". The table shows actual axis changes after mirroring and clipping.</p>";
}
setup();
