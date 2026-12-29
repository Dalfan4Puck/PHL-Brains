"use strict";
const $=id=>document.getElementById(id);
const el=(tag,text)=>{const e=document.createElement(tag); e.textContent=text;return e};
const seconds=frame=>(frame/30).toFixed(2)+" s";
const timeText=frame=>(frame/30).toFixed(2);
const role=n=>n<5?"Red":"Blue";
const query=new URL(location.href).searchParams;
let d,side=0,duo,step=0,last=0,rate=1,active=false,limit=1,request=0;
const colors=["#d92c51","#0b6ada"];
function unpack(item){
  const data=atob(item.packed);
  if(data.length!==(item.n+1)*86)throw Error("Malformed recording");
  const bytes=new DataView(Uint8Array.from(data,c=>c.charCodeAt(0)).buffer);
  item.points=Array.from({length:item.n+1},(_,i)=>Array.from({length:43},(_,j)=>
    bytes.getInt16(86*i+2*j,true)/100));
}
function paint(canvas,item,frame,sim){
  const ctx=canvas.getContext("2d");
  const k=Math.min(item.n,frame);
  const f=item.points[k];
  const left=f[2],top=f[0];
  ctx.setTransform(16,0,0,16,780,405);
  ctx.clearRect(-50,-26,100,52);
  function paintPath(fill,stroke,width){
    if(fill){ctx.fillStyle=fill;ctx.fill()}
    if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}
  }
  function dot(x,y,r,fill,outline,w){
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);paintPath(fill,outline,w);
  }
  function line(x1,y1,x2,y2,col,w){
    ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);paintPath(null,col,w);
  }
  ctx.beginPath();ctx.roundRect(-46.5,-22.5,93,45,13.5);
  paintPath("#f7fbff","#98b2cd",.35);
  ctx.save();ctx.clip();
  ctx.lineCap="round";
  line(0,-23,0,23,"#e57c91",.21);
  dot(0,0,6.2,null,"#a3c3e2",.19);
  dot(0,0,.38,"#78aad5");
  for(const s of [-1,1]){
    const g=40.26*s;
    line(15*s,-23,15*s,23,"#81addc",.35);
    dot(g,0,2.95,"#cae5ff");
    ctx.fillStyle="#f7fbff";ctx.fillRect(s>0?g:g-3.2,-3.3,3.2,6.6);
    line(g,-23,g,23,"#ed91a6",.14);
    ctx.beginPath();ctx.roundRect(s>0?g:g-2.1,-1.72,2.1,3.44,.35);
    paintPath("#f7dde5","#bd2942",.28);
    for(const y of [-10,10]){
      dot(31*s,y,5.25,null,"#f1c7d2",.14);
      dot(31*s,y,.35,"#e3a5b4");
    }
  }
  // Draw only observed positions. A short trail helps separate rebounds
  // from stick motion without synthesizing intermediate puck contacts.
  for(let i=Math.max(1,k-9);i<=k;i++){
    const a=item.points[i-1],b=item.points[i];
    line(a[2],a[0],b[2],b[0],"rgba(7,35,54,"+(10-k+i)*.065+")",.35);
  }
  for(let j=0;j<10;j++){
    const a=3+j*4,x=f[a+1],y=f[a],tx=f[a+3],ty=f[a+2],c=colors[j<5?0:1];
    line(x,y,tx,ty,"#10273f",.24);
    dot(tx,ty,.32,c,"white",.11);
  }
  for(let j=0;j<10;j++){
    const a=3+j*4,x=f[a+1],y=f[a],c=colors[j<5?0:1];
    const entry=sim&&j%5===0;
    const t=j%5===4?"G":entry?(j===side*5?"A":"B"):"";
    if(entry)dot(x,y,1.75,"#ccf5eb","#087b6d",.28);
    dot(x,y,t?1.35:1.13,c,"white",.26);
    if(t){
      ctx.fillStyle="white";ctx.font="bold 1.6px Arial";ctx.textAlign="center";ctx.textBaseline="middle";
      ctx.fillText(t,x,y+.07);
    }
  }
  if(f[1]>.2)dot(left,top,.82+Math.min(1.2,f[1]),null,"#ea970d",.24);
  dot(left,top,.72,"#101827","#ffce4d",.31);
  ctx.restore();
}
function describe(e){
  if(e.kind==="pass")return "Pass completed";
  if(e.kind==="handle")return e.kept?"Puck kept after move":"Control ended after move";
  if(e.kind==="shot")return e.corner?"High corner path":e.placed?"Edge or high path":
    e.target?"On-frame shot":"Shot without tracked target";
  return "";
}
function draw(){
  const frame=Math.min(limit,Math.floor(step));
  $("progress").value=frame;
  $("time").textContent=timeText(frame)+" / "+seconds(limit);
  $("progress").setAttribute("aria-valuetext",seconds(frame));
  for(let n=0;n<2;n++){
    const r=duo[n], ended=frame>=r.n;
    paint($("sheet"+n),r,frame,n===0);
    $("elapsed"+n).textContent=timeText(Math.min(frame,r.n))+" / "+seconds(r.n);
    const e=r.events.filter(e=>e.frame+1<=frame&&e.frame+46>=frame).at(-1);
    $("message"+n).textContent=ended?"Recording ended":e?role(e.actor)+" · "+describe(e):"Red →   ·   Blue ←";
  }
}
function playing(on){
  active=on;
  cancelAnimationFrame(request);
  if(active){
    if(step>=limit)step=0;
    last=performance.now();
    request=requestAnimationFrame(advance);
  }
  $("play").textContent=active?"Pause":step>=limit?"Replay":"Play";
}
function advance(now){
  if(!active)return;
  step=Math.min(limit,step+Math.max(0,now-last)*.03*rate);
  last=now;
  draw();
  if(step>=limit)playing(false);
  else request=requestAnimationFrame(advance);
}
function seek(k){
  step=Math.max(0,Math.min(limit,k));
  playing(false);
  draw();
}
function stats(){
  const table=$("stats");
  table.replaceChildren();
  const count=(a,b)=>b?a+" / "+b:"—";
  for(const [label,value] of [
    ["Time played",r=>seconds(r.n)],
    ["Loose outside completed plays",r=>r.loose.toFixed(1)+"%"],
    ["Kept / attempted handles",r=>count(r.kept,r.moves)],
    ["Completed passes",r=>r.passes],
    ["On frame / hard attempts",r=>count(r.targets,r.shots)],
    ["Edge or high / on frame",r=>count(r.placed,r.targets)],
  ]){
    const line=el("tr",""),head=el("th",label);head.scope="row";
    line.append(head,...duo.map(r=>el("td",value(r))));table.append(line);
  }
}
function entry(n,at){
  side=n;
  duo=[d.plays[side],d.other];
  limit=Math.max(...duo.map(i=>i.n));
  $("progress").max=limit;
  $("side").value=side;
  $("bot").textContent="A · "+d.players[0]+"   /   B · "+d.players[1];
  $("single").href="../film/"+d.id+".html?shift="+(d.pair*2+side+1);
  $("phl").textContent="PHL · "+d.game;
  for(const [j,p] of duo.entries()){
    const sel=$("events"+j);
    const who=j===0?"Bot":"Human";
    sel.replaceChildren(new Option(who+" events · "+p.events.length,""));
    for(const e of p.events){
      const f=e.frame+1;
      sel.append(new Option(seconds(f)+" · "+role(e.actor)+" · "+describe(e),String(f)));
    }
    sel.disabled=!p.events.length;
    sel.onchange=()=>{
      if(sel.value!=="")seek(Number(sel.value)-30);
      sel.selectedIndex=0;
    };
  }
  stats();
  seek(at);
}
function init(){
  d=JSON.parse($("archive").textContent);
  for(const p of [...d.plays,d.other])unpack(p);
  $("back").href="../index.html?run="+d.id;
  $("origin").textContent="Human example · "+d.game+", interval "+d.interval+", frame "+d.frame+
    ". The nearest opening for "+d.start+" in the training sample. A shorter clock can mean a change of lineup or a break in recording.";
  for(const [id,kind] of d.schedule)$("scene").append(new Option(id+" · "+kind,id));
  $("scene").value=d.start;
  $("scene").onchange=()=>{
    location.href=d.id+"-"+$("scene").value+".html?side="+side;
  };
  for(const n of [0,1]){
    const label=d.players[0]+" in "+(n?"blue":"red");
    $("side").append(new Option(label,String(n)));
  }
  $("side").onchange=()=>{
    entry(Number($("side").value),Math.floor(step));
    try{
      const href=new URL(location.href);
      href.searchParams.set("side",side);
      history.replaceState(null,"",href);
    }catch{}
  };
  $("progress").oninput=()=>seek(Number($("progress").value));
  $("play").onclick=()=>playing(!active);
  $("prev").onclick=()=>seek(Math.floor(step)-1);
  $("next").onclick=()=>seek(Math.floor(step)+1);
  $("speed").onchange=()=>{rate=Number($("speed").value)};
  document.addEventListener("visibilitychange",()=>{if(document.hidden)playing(false)});
  document.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||["SELECT","INPUT"].includes(e.target.tagName))return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();
      seek(Math.floor(step)+(e.key==="ArrowLeft"?-1:1));
    }else if(e.key===" "&&e.target.tagName!=="BUTTON"){
      e.preventDefault();
      if(!e.repeat)playing(!active);
    }
  });
  entry(query.get("side")==="1"?1:0,0);
  $("study").hidden=false;
}
try{init()}catch(error){
  $("warning").hidden=false;
  console.error(error);
}
