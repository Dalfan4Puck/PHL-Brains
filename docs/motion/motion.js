"use strict";
(() => {
const $ = id => document.getElementById(id);
const entries = window.PHL_MOTION;
const params = new URLSearchParams(location.search);
const sides = [0, 1];
const palette = {ink:"#123550", blade:"#00877e", puck:"#cf4612", enemy:"#c02e51", team:"#205fc4", faint:"#b9cfdc"};
let current, plays, first, last, tick, animation = 0, start = 0;
let kind = params.get("clip") || "across", camera = params.get("view") === "ice" ? "ice" : "hands";

function units(draw, color, x, y, r, line, border) {
  draw.beginPath(); draw.arc(x,y,r,0,Math.PI*2); draw.fillStyle=color; draw.fill();
  if (line) {draw.strokeStyle=border; draw.lineWidth=line; draw.stroke();}
}
function curve(draw, pts, color, width, dash=[]) {
  if (!pts.length) return;
  draw.beginPath(); draw.moveTo(...pts[0]);
  for (const p of pts.slice(1)) draw.lineTo(...p);
  draw.lineJoin="round"; draw.lineCap="round"; draw.lineWidth=width;
  draw.setLineDash(dash); draw.strokeStyle=color; draw.stroke(); draw.setLineDash([]);
}
function tag(draw, text, x, y, color="#48677d") {
  draw.font="bold 20px system-ui, sans-serif"; draw.fillStyle=color;draw.fillText(text,x,y);
}
function body(clip,t) {return clip.b[t][clip.ids.indexOf(clip.player)];}
function view(c,k,staticIce) {
  const [sx,sz,fx,fz]=body(c,k);
  const side=c.player<5?1:-1;
  const shot=isShot();
  // The ice view follows the puck after a release. Carry clips use a fixed camera.
  if(staticIce) {
    const [x,,z]=c.puck[k];
    const zoom=shot? .0195 : .028;
    const a=body(c,c.mark);
    const z0=shot ? z : a[1] + side*1900;
    const x0=shot ? x : a[0];
    return (u,v)=>[480+(u-x0)*side*zoom,344-(v-z0)*side*zoom];
  }
  const scale=.125;
  return (x,z)=>[480+scale*((x-sx)*fz-(z-sz)*fx)/1000,512-scale*((x-sx)*fx+(z-sz)*fz)/1000];
}
function surface(j) {
  const {clip:c}=plays[j], k=c.mark+tick;
  const g=$("surface"+j).getContext("2d"), ice=camera==="ice";
  const world=view(c,k,ice);
  const point=(t,disk)=>{
    const p=disk ? c.puck[t] : body(c,t).slice(4);
    return (ice?world:view(c,t,false))(p[0],p[2]);
  };
  const pin=body(c,k), who=pin.slice(0,2), center=world(...who);
  const blade=point(k,false), puck=point(k,true);
  g.clearRect(0,0,960,604);g.fillStyle="#f6fbfe";g.fillRect(0,0,960,604);
  if(ice) {
    g.fillStyle="#d7e7f0";g.fillRect(0,0,960,604);
    const [a,b]=world(-22500,-46500), [z,q]=world(22500,46500);
    const scale=Math.abs(a-z)/45000;
    g.beginPath();g.roundRect(Math.min(a,z),Math.min(q,b),Math.abs(z-a),Math.abs(q-b),13500*scale);
    g.fillStyle="#fcfeff"; g.fill();g.strokeStyle="#a5bfce";g.lineWidth=6;g.stroke();
    curve(g,[world(-22500,0),world(22500,0)],"#efb3c0",3);
    for(const sign of [-1,1]){
      const ends=[-22500,22500];
      curve(g,ends.map(x=>world(x,15500*sign)),"#aec8ed",5);
      curve(g,[-20200,20200].map(x=>world(x,40259*sign)),"#eea0b1",3);
      const net=(x,y)=>world(x,sign*y);
      curve(g,[net(-1720,40259),net(-1720,41800),net(1720,41800),net(1720,40259)],"#bd2145",6);
    }
    // Instantaneous scoring aperture at the measured puck. No prediction,
    // goalie model, reconstructed input or future frame is needed.
    const attack=c.player<5?1:-1;
    const [px,,pz]=c.puck[k];
    const depth=40259.24-attack*pz, half=1719.1;
    const angle=Math.atan2(2*half*depth,depth*depth+px*px-half*half)*180/Math.PI;
    if(depth>0 && depth<=30000) {
      const left=world(-half,40259.24*attack),right=world(half,40259.24*attack);
      g.beginPath();g.moveTo(...puck);g.lineTo(...left);g.lineTo(...right);g.closePath();
      g.fillStyle="rgba(24,152,142,.10)";g.fill();
      curve(g,[left,puck,right],"#88bcb6",2,[8,6]);
      tag(g,"Goal angle  "+angle.toFixed(1)+"°",24,76,"#10736b");
    }
    const way=[world(who[0],who[1]),world(who[0]+pin[2]*1.25,who[1]+pin[3]*1.25)];
    curve(g,way,palette.ink,5);
    tag(g,"ATTACK  ↑",24,42);

    c.ids.forEach((id,i)=>{
      if(id===c.player)return;
      const [x,z,dx,dz,sx,,sz]=c.b[k][i];
      const ally=(id<5)===(c.player<5);
      const color=ally?palette.team:palette.enemy;
      const at=world(x,z), stick=world(sx,sz);
      curve(g,[at,stick],color,3.5);
      units(g,color,...stick,4);
      units(g,color,...at,id%5===4?16:13,2,"#fff");
      if(id%5===4)tag(g,"G",at[0]-7,at[1]+7,"white");
      else curve(g,[at,world(x+dx*.37,z+dz*.37)],"#fff",2.6);
    });
  } else {
    for(let x=-2;x<=2;x++)curve(g,[world(who[0]+x*pin[3],who[1]-x*pin[2]),[480+125*x,0]],x? "#dce8ee":"#9ab2c5",2,[6,7]);
    for(let z=0;z<=3;z++)curve(g,[[0,512-z*125],[960,512-z*125]],"#dae6ee",2,[6,7]);
    tag(g,"FORWARD  ↑",24,42);
    tag(g,"1 m",18,378);tag(g,"2 m",18,253);tag(g,"3 m",18,128);
    tag(g,"LEFT",24,568); tag(g,"RIGHT",866,568);
  }
  if($("trails").checked) {
    const n=ice?19:11;
    for(let t=Math.max(k-n+1,1);t<=k;t++){
      g.globalAlpha=.13+.56*(1-(k-t)/n);
      if(ice) curve(g,[world(...body(c,t-1).slice(0,2)),world(...body(c,t).slice(0,2))],palette.ink,5);
      for(const d of [false,true])curve(g,[point(t-1,d),point(t,d)],d?palette.puck:palette.blade,ice?4:7);
    }
    g.globalAlpha=1;
  }
  curve(g,[center,blade],palette.ink,ice?5:8);
  units(g,palette.ink,...center,ice?15:39,ice?2:5,"white");
  if(!ice)curve(g,[[center[0]-13,center[1]+6],[center[0],center[1]-14],[center[0]+13,center[1]+6]],"white",6);
  const height=body(c,k)[5]*.001;
  units(g,height>.18?"white":"#91f0dd",...blade,ice?8:16,ice?4:6,palette.blade);
  if(!ice)tag(g,"Blade  "+height.toFixed(2)+" m",24,77,palette.blade);
  units(g,palette.puck,...puck,ice?8:12,ice?2:4,"#fff");
  if(!ice&&(puck[0]<0||puck[0]>960||puck[1]<0||puck[1]>604)){
    tag(g,"Puck out of view",700,42,palette.puck);
  }
  if(isShot()) {
    const h=c.puck[k][1]*.001;
    tag(g,"Puck  "+h.toFixed(2)+" m",24,ice?574:110,palette.puck);
  }
}
function isShot(){return kind==="aim"||kind==="wide"||kind==="power";}
function stop() {cancelAnimationFrame(animation);animation=0;$("play").textContent="Play";}
function paint(t) {
  tick=Math.max(first,Math.min(last,t));
  $("clock").value=tick;
  const time=(tick/30).toFixed(2);
  $("timestamp").textContent=(tick>0?"+":"")+time+" s"+(isShot()?" from release":" from carry start");
  sides.forEach(surface);
}
function play() {
  if(animation){stop();return;}
  if(tick>=last)paint(first);
  start=performance.now();
  const base=tick;
  $("play").textContent="Pause";
  function frame(now){
    const i=base+Math.floor((now-start)*.03*Number($("rate").value));
    const period=last-first+1;
    const next=first+((i-first)%period+period)%period;
    if(next!==tick)paint(next);
    animation=requestAnimationFrame(frame);
  }
  animation=requestAnimationFrame(frame);
}
function stats() {
  const fast=$("sample").value==="fast";
  const columns=[entries.phl.data,current.data].map(d=>fast?d.fast:d.all);
  const table=$("stats");
  table.replaceChildren();$("opponent").textContent=current.name;
  const total=x=>x.n.toLocaleString("en-US");
  const number=(k,s="",n=2)=>x=>x.n?x[k].toLocaleString("en-US",{minimumFractionDigits:n,maximumFractionDigits:n})+s:"—";
  const ratio=k=>x=>x.n?x[k]+" / "+total(x):"—";
  const labels=[
    ["Seconds sampled",total],["Games or starts",x=>x.shifts],
    ["Skating speed",number("speed"," m/s")],["Toward goal",number("forward"," m")],
    ["Blade travel",number("travel"," m")],["Blade span",number("blade"," m")],
    ["Puck span",number("puck"," m")],["Blade to puck",number("gap"," m")],
    ["Direction changes",number("turns","",1)],["Across",ratio("across")],["Across and back",ratio("back")]];
  for(const [label,text] of labels){
    const tr=table.insertRow(); tr.insertCell().textContent=label;
    for(const c of columns)tr.insertCell().textContent=text(c);
  }
  const speedNote=current.drill
    ?"At 6–8.2 m/s. Human carries have an opposing skater at least 3 m away on average. The solo drill has no opponent. "
    :null;
  $("population").textContent=(fast?speedNote||"Only seconds at 6–8.2 m/s with an average of at least 3 m to the nearest opposing skater. ":"Every complete second of a controlled carry. ")+"The table covers the whole sample. Seconds from the same game are related.";
}
function address(){
  const p=new URLSearchParams({run:$("match").value,clip:kind,view:camera});
  if(location.protocol.startsWith("http"))history.replaceState(null,"","?"+p.toString());
}
function selectCamera(name){
  camera=name;
  for(const b of $("camera").children)b.setAttribute("aria-pressed",String(b.dataset.view===name));
  $("note").textContent=name==="ice"?"Red rivals · Blue teammates · G goalie":"Skater faces up · Grid spacing 1 m";
  address();paint(tick);
}
function selectClip(name){
  stop();
  const available=Object.keys(current.data.reels).filter(k=>entries.phl.data.reels[k]);
  if(!available.length)throw Error("No comparable clips in this recording.");
  kind=available.includes(name)?name:available[0];
  for(const button of $("clips").children){
    button.disabled=!available.includes(button.dataset.clip);
    button.setAttribute("aria-pressed",String(button.dataset.clip===kind));
  }
  plays=[entries.phl,current].map(d=>d.data.reels[kind]);
  first=Math.max(...plays.map(d=>-d.clip.mark));
  last=Math.min(...plays.map(d=>d.clip.puck.length-1-d.clip.mark));
  $("clock").min=first;$("clock").max=last;
  $("entry").textContent=current.name;
  for(const j of sides) {
    const {metric:m,clip:c}=plays[j];
    const [label,id]=c.key.split(".");
    $("who"+j).textContent=j&&current.drill?"Start "+Number(id)+" · "+(c.frame/30).toFixed(2)+" s":label+" · "+(j?"shift ":"part ")+(j?Number(id):Number(id)+1)+" · "+(c.frame/30).toFixed(2)+" s";
    const info=$("facts"+j);info.replaceChildren();
    const details=isShot()?[["Skating",m.speed.toFixed(1)+" m/s"],["Distance",m.depth.toFixed(1)+" m"],["Puck speed",m.flight.toFixed(1)+" m/s"],["Flight",m.placed?"High / edge":m.target?"On target":"Off target"]]:
      [["Skating",m.speed.toFixed(1)+" m/s"],["Blade path",m.travel.toFixed(2)+" m"],["Side changes",m.changes],["Toward goal",(m.forward>0?"+":"")+m.forward.toFixed(1)+" m"]];
    for(const [title,value] of details){
      const box=document.createElement("div"),n=document.createElement("b");
      n.textContent=value;box.append(n,title);info.append(box);
    }
  }
  const lines={
    usual:"Each example is near its own group’s median on several measures. The candidates come from controlled seconds at speed in space.",
    quiet:"These are the shortest blade paths at speed in space, or across all full seconds if the sample has no such carries.",
    across:"These are selected examples at speed in space. A return takes priority, then a wide exchange. The table below shows how often they happen.",
    aim:"A shot with a projected flight on target. Each sample prefers high or wide placement, then a release near 12 m. The zero frame is the estimated launch.",
    power:"Fastest estimated on-target release with at least 0.8 seconds of lead-in. A high point from each recording. A save still counts as on target.",
    wide:"Releases without a confirmed target. A miss, a block or incomplete tracking can all count here. The zero frame is the estimated launch."
  };
  $("explain").textContent=lines[kind]+" "+current.note;
  tick=Math.max(first,Math.min(last,isShot()?-2:13));
  selectCamera(isShot()?"ice":"hands");
  stats();
}
function matchup(){
  current=entries[$("match").value];
  selectClip(kind);
}
function step(n){stop();paint(tick+n);}
try {
  if(!entries || !entries.phl)throw Error("Missing recordings.");
  for(const [key,row] of Object.entries(entries)){
    if(key!=="phl")$("match").add(new Option(row.title,key));
  }
  const requested=params.get("run"),requestedView=params.get("view");
  if([...$("match").options].some(o=>o.value===requested))$("match").value=requested;
  $("match").onchange=matchup; $("sample").onchange=stats;
  for(const btn of $("clips").children)btn.onclick=()=>selectClip(btn.dataset.clip);
  for(const btn of $("camera").children)btn.onclick=()=>selectCamera(btn.dataset.view);
  $("play").onclick=play;$("next").onclick=()=>step(1);$("prev").onclick=()=>step(-1);
  $("clock").oninput=()=>{stop();paint(Number($("clock").value));};
  $("rate").onchange=()=>{if(animation){stop();play();}};
  $("trails").onchange=()=>paint(tick);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.metaKey||e.ctrlKey||/INPUT|SELECT|BUTTON/.test(e.target.tagName))return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();step(e.key==="ArrowLeft"?-1:1);}
    else if(e.key===" "){e.preventDefault();play();}
  });
  matchup();
  if(requestedView==="hands"||requestedView==="ice")selectCamera(requestedView);
  $("study").hidden=false;
} catch(e) {
  $("failure").hidden=false;$("failure").textContent="Could not load this comparison. "+e.message;
}
})();
