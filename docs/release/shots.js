"use strict";
(() => {
const $ = id => document.getElementById(id);
const starts = window.PHL_SHOTS;
const labels = ["Repeat","Power","Quick"];
const param = new URLSearchParams(location.search);
const filters = {
  all: () => true,
  mid: r => r.distance >= 12 && r.distance <= 20,
  fast: r => r.shots[2].fast && !r.shots[1].fast,
  loss: r => !r.shots[2].on && r.shots[1].on,
  back: r => r.shots.some(s => s.face === "Backhand")
};
let kind = Object.hasOwn(filters,param.get("group")) ? param.get("group") : "all";
let list, current, last, tick = 0, playId = 0, origin = 0;
const clamp = (n,lo,hi) => Math.max(lo,Math.min(n,hi));
const number = n => String(n+1).padStart(3,"0");
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function line(ctx, points, color, size=2) {
  if (!points.length) return;
  ctx.beginPath(); ctx.moveTo(...points[0]);
  for (const p of points.slice(1)) ctx.lineTo(...p);
  ctx.lineCap="round"; ctx.lineJoin="round"; ctx.strokeStyle=color; ctx.lineWidth=size; ctx.stroke();
}
function circle(ctx,x,y,r,fill,border=fill,w=1) {
  ctx.beginPath(); ctx.arc(x,y,r,0,2*Math.PI); ctx.fillStyle=fill; ctx.fill();
  ctx.lineWidth=w; ctx.strokeStyle=border; ctx.stroke();
}
function text(ctx,t,x,y,shade="#436177") {
  ctx.fillStyle=shade; ctx.font="bold 23px system-ui,sans-serif"; ctx.fillText(t,x,y);
}
function net(ctx,s) {
  const x=533, y=33, width=146, height=68;
  for(let i=0;i<=6;i++) {
    const h=y+height*i/6, v=x+width*i/6;
    line(ctx,[[x,h],[x+width,h]],"#d4e1e9",1.8);
    line(ctx,[[v,y],[v,y+height]],"#d4e1e9",1.8);
  }
  line(ctx,[[x,y+height],[x,y],[x+width,y],[x+width,y+height]],"#a2465c",5);
  line(ctx,[[x-8,y+height],[x+width+8,y+height]],"#afc2d0",2);
  if (!s.shot) return;
  const at=x+width/2+clamp(s.x/1.7191,-1.24,1.24)*width/2;
  const up=y+height*(1-clamp(s.y/1.6039,0,1.25));
  circle(ctx,at,up,10,s.on?"#00897c":"#d24c1c","#fff",3);
}
function frame(s,j) {
  const ctx=$("ice"+j).getContext("2d");
  const at=Math.min(s.frames.length-1,tick);
  const raw=s.frames[at];
  const point=(f,k)=>[360+f[k]*.110,451-f[k+1]*.110];
  ctx.clearRect(0,0,720,544);
  ctx.fillStyle="#f7fbff";ctx.fillRect(0,0,720,544);
  for(let x=-2;x<=2;x++) {
    const v=360+x*110;
    line(ctx,[[v,0],[v,544]],x===0?"#bbcfdc":"#deebf1",x===0?2.8:1.6);
  }
  for(let y=11;y<544;y+=110) line(ctx,[[0,y],[720,y]],"#dfebf2");
  const mint="#00877e",orange="#cf4612",ink="#122d46";
  const [bx,by]=point(raw,0), [px,py]=point(raw,3);
  if ($("trails").checked) {
    const path=s.frames.slice(Math.max(at-22,0),at+1);
    line(ctx,path.map(f=>point(f,0)),"#6bd8c4",8);
    line(ctx,path.map(f=>point(f,3)),"#f2a370",6);
  }
  const start=[360-55*current.hand,418];
  line(ctx,[start,[bx,by]],ink,10);
  line(ctx,[[360,451],start],ink,12);
  circle(ctx,360,451,32,ink,"#fff",5);
  line(ctx,[[347,454],[360,439],[373,454]],"#fff",5);
  circle(ctx,bx,by,16,raw[2]>180?"#fff":"#50ddc9",mint,6);
  const outside=px<14||px>706||py<14||py>530;
  if (outside) {
    const left=clamp(px,25,692), top=clamp(py,24,518);
    const a=Math.atan2(py-top,px-left);
    ctx.save();ctx.translate(left,top);ctx.rotate(a);
    line(ctx,[[-7,-9],[5,0],[-7,9]],orange,6);ctx.restore();
  } else circle(ctx,px,py,13,orange,"#fff",3.5);
  if (s.tick>0 && tick===s.tick) circle(ctx,bx,by,30,"transparent",orange,3);
  ctx.fillStyle="#f7fbffed"; ctx.fillRect(8,10,186,78);
  text(ctx,(raw[6]/1000).toFixed(1)+" m/s",21,42,ink);
  text(ctx,at===s.tick?"Contact":at<s.tick?"Loading":s.tick<0?"No touch":"After contact",21,73);
  net(ctx,s);
  text(ctx,s.face==="None"?"No contact":s.face,20,517);
  text(ctx,"1 m",601,516); line(ctx,[[564,483],[674,483]],"#728b9c",3);
  for(const x of [564,674]) line(ctx,[[x,476],[x,490]],"#728b9c",3);
}
function draw(t) {
  tick=clamp(t,0,last);
  $("clock").value=tick;
  $("timestamp").textContent=(tick*10)+" ms / "+(last*10)+" ms";
  $("prev").disabled=tick===0; $("next").disabled=tick===last;
  current.shots.forEach(frame);
}
function stop() {
  if(playId) cancelAnimationFrame(playId);
  playId=0; $("play").textContent="Play";
}
function show(t) {
  const dt=(t-origin)*Number($("rate").value);
  if(dt>=last*10+195) {origin=t;draw(0);}
  else draw(Math.floor(dt/10));
  playId=requestAnimationFrame(show);
}
function play() {
  if (tick===last) draw(0);
  origin=performance.now()-tick*10/Number($("rate").value);
  $("play").textContent="Pause"; playId=requestAnimationFrame(show);
}
function result(s) {
  return s.corner?"High corner":s.placed?"Placed":s.on?"On frame":s.shot?"Off target":"No shot";
}
function select(index,auto) {
  stop();
  current=list.find(r=>r.index===index) || list[0];
  $("which").value=current.index;
  last=Math.max(...current.shots.map(s=>s.frames.length))-1;
  $("clock").max=last;
  current.shots.forEach((s,j) => {
    $("badge"+j).textContent=result(s);
    $("badge"+j).parentElement.dataset.hit=String(s.on);
    const box=$("facts"+j);
    box.replaceChildren();
    for(const [cap,val] of [["Launch",s.shot?s.speed.toFixed(1)+" m/s":"—"],
        ["Contact",s.tick>0?s.tick*10+" ms":"—"],["Height",s.shot&&s.y<10?s.y.toFixed(2)+" m":s.shot?"High":"—"]]) {
      const part=document.createElement("span"),value=document.createElement("b");
      value.textContent=val;part.append(value,cap);box.append(part);
    }
  });
  $("explain").textContent="Start "+number(current.index)+" · "+current.distance.toFixed(1)+
      " m from the skater to the goal · "+current.speed.toFixed(1)+" m/s forward. The speed on the ice follows the puck. The values below show the release.";
  const url=new URL(location.href);
  url.searchParams.delete("tick");url.searchParams.set("start",String(current.index+1));url.searchParams.set("group",kind);
  history.replaceState(null,"",url);
  draw(auto?0:clamp(current.shots[2].tick,0,last));
  if(auto)play();
}
function browse(group,index,auto) {
  kind=group;list=starts.filter(filters[group]);
  $("which").replaceChildren(...list.map(r=>new Option(
    "Start "+number(r.index)+" · "+r.distance.toFixed(1)+" m",String(r.index))));
  for(const b of document.querySelectorAll("[data-case]")) {
    b.setAttribute("aria-pressed",String(b.dataset.case===kind));
    b.disabled=!starts.some(filters[b.dataset.case]);
  }
  $("headline").textContent=list.length+" starting poses";
  $("stats").replaceChildren();
  for(let j=0;j<3;j++) {
    const series=list.map(o=>o.shots[j]), on=series.filter(s=>s.on);
    const times=on.map(s=>s.tick*10).sort((a,b)=>a-b);
    const n=times.length;
    const median=n?(times[Math.floor(n/2)]+times[Math.floor((n-1)/2)])/2+" ms":"—";
    const row=$("stats").insertRow();
    for(const v of [labels[j],on.length+"/"+list.length,on.filter(s=>s.placed).length,on.filter(s=>s.fast).length,median]) {
      row.insertCell().textContent=v;
    }
  }
  select(index,auto);
}
function shift(step) {
  const i=(list.indexOf(current)+step+list.length)%list.length;
  select(list[i].index,Boolean(playId));
}
$("prior").onclick=()=>shift(-1); $("forward").onclick=()=>shift(1);
$("which").onchange=()=>select(Number($("which").value),Boolean(playId));
$("prev").onclick=()=>{stop();draw(tick-1);};
$("next").onclick=()=>{stop();draw(tick+1);};
$("clock").oninput=e=>{stop();draw(Number(e.target.value));};
$("trails").onchange=()=>draw(tick);
$("rate").onchange=()=>{if(playId){stop();play();}};
$("play").onclick=()=>playId?stop():play();
for(const b of document.querySelectorAll("[data-case]")) b.onclick=()=>browse(b.dataset.case,-1,Boolean(playId));
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
$("study").hidden=false;
if(!starts.some(filters[kind])) kind="all";
browse(kind,Number(param.get("start")||"103")-1,!reduced && !param.has("tick"));
if(param.has("tick"))draw(parseInt(param.get("tick"),10)||0);
})();
