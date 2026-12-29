(() => {
  "use strict";
  const $ = id => document.getElementById(id), rows = window.PHL_FLIGHT;
  if (!rows || rows.length !== 317) {
    $("missing").textContent="Could not load the recordings.";
    return;
  }
  const snap=window.PHL_SNAP;
  const ready=snap?.snap?.length===rows.length&&snap?.glide?.length===rows.length;
  if(ready)rows.forEach((row,i)=>{ row.snap=snap.snap[i];row.glide=snap.glide[i]; });
  else for (const opt of $("model").options)if(["snap","glide"].includes(opt.value))opt.disabled=true;
  const colors = {ink:"#142c47", blade:"#008773", ice:"#f5fbff", dash:"#d16820", grid:"#d7e7f0", blue:"#186cbe"};
  const label={drive:"Drive",pulse:"Pulse",linear:"Drive",...(ready?{snap:"Snap",glide:"Snap"}:{})};
  const query=new URLSearchParams(location.search);
  const tests={
    all:()=>true, miss:v=>v.aimed&&!v.flags[0], goal:v=>v.flags[0], quick:v=>v.flags[5],
    corner:v=>v.flags[8],power:v=>v.flags[6],
    gain:(v,r)=>model==="snap"?r.snap.flags[5]&&!r.drive.flags[5]:model==="glide"?r.glide.flags[5]&&!r.linear.flags[5]:r.drive.flags[5]&&!r.pulse.flags[5],
    loss:(v,r)=>model==="snap"?r.drive.flags[5]&&!r.snap.flags[5]:model==="glide"?r.linear.flags[5]&&!r.glide.flags[5]:r.pulse.flags[5]&&!r.drive.flags[5]
  };
  let model=Object.hasOwn(label,query.get("model")) ? query.get("model") : "drive";
  let filter=Object.hasOwn(tests,query.get("filter")) ? query.get("filter") : "all";
  let menu=[], id=(Number(query.get("start"))||22)-1, step=1, last=null, raf=0, clock=0;
  const clamp=(x,lo,hi)=>Math.min(hi,Math.max(x,lo));
  const unit=(p,k)=>p[k]/100;
  const speed=v=>(v/100).toFixed(1)+" m/s";
  const goal=40.25924;
  function path(c,p,color,w,dash) {
    if(p.length<2)return;
    c.strokeStyle=color;c.lineWidth=w;c.lineJoin=c.lineCap="round";
    c.setLineDash(dash||[]);c.beginPath();
    p.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.setLineDash([]);
  }
  function point(c,[x,y],r,fill,edge,width=2) {
    c.beginPath();c.arc(x,y,r,0,2*Math.PI);
    if(fill){c.fillStyle=fill;c.fill();}
    if(edge){c.strokeStyle=edge;c.lineWidth=width;c.stroke();}
  }
  function text(c,words,x,y,col,align="left") {
    c.font="600 20px system-ui";c.fillStyle=col;c.textAlign=align;c.fillText(words,x,y);
  }
  function rink(v) {
    const c=$("rink").getContext("2d"), a=v.samples, now=a[step-1];
    const bottom=Math.min(32,...a.map(p=>Math.min(p[2],p[5])/100))-1.4;
    const left=Math.min(-3,...a.map(p=>Math.min(p[0],p[4])/100))-1.2;
    const right=Math.max(3,...a.map(p=>Math.max(p[0],p[4])/100))+1.2;
    const top=goal+3.4, scale=Math.min(840/(right-left),550/(top-bottom));
    const xyz=(x,z)=>[440+(x-(left+right)/2)*scale,300+((top+bottom)/2-z)*scale];
    const pos=(p,k=0,l=2)=>xyz(unit(p,k),unit(p,l));
    c.fillStyle=colors.ice;c.fillRect(0,0,880,596);
    for(let x=-24;x<=24;x+=2)path(c,[xyz(x,-20),xyz(x,56)],colors.grid,1.3);
    for(let z=-20;z<=48;z+=2)path(c,[xyz(-60,z),xyz(60,z)],colors.grid,1.3);
    const [gx,gy]=xyz(0,goal);
    c.beginPath();c.arc(gx,gy,scale*2.42,0,Math.PI);c.fillStyle="#cbe4fa";c.fill();
    path(c,[xyz(-100,goal),xyz(100,goal)],"#e7aaae",2.4);
    const n=1.7191;
    path(c,[xyz(-n,goal),xyz(-n,goal+1.25),xyz(n,goal+1.25),xyz(n,goal)],"#c54254",5);
    for(const x of [-n,n])point(c,xyz(x,goal),5,"#b83850");
    text(c,"GOAL LINE",gx,gy-1.25*scale-13,"#98404a","center");
    if(v.estimate>0&&v.early.length) {
      const e=xyz(unit(v.early,0),goal);
      path(c,[pos(a[v.estimate-1]),e],colors.dash,4,[10,10]);
      point(c,e,8,"white",colors.dash,4);
    }
    path(c,a.slice(0,step).map(p=>pos(p,4,5)),"#7eb8eb",4);
    path(c,a.slice(Math.max(0,step-25),step).map(p=>pos(p,6,7)),colors.blade,4);
    path(c,a.slice(0,step).map(p=>pos(p)),colors.ink,5);
    const body=pos(now,4,5),tip=pos(now,6,7);
    path(c,[body,tip],colors.blade,5);
    point(c,body,clamp(scale*.46,11,17),colors.blue,"#fff",3);
    point(c,tip,6,colors.blade);
    if(now[12])point(c,pos(now),14,null,colors.dash,4);
    point(c,pos(now),8,colors.ink,"white",2);
    if(v.score>0&&step>=v.score)text(c,"GOAL",gx,gy+2.5*scale+24,colors.blade,"center");
    text(c,"Puck height  "+unit(now,1).toFixed(2)+" m",18,571,colors.ink);
  }
  function hands(canvas,points,index,hand,span,touch,ended) {
    const c=canvas.getContext("2d"), x0=248,y0=306,s=.82;
    const pos=(p,n)=>[x0+s*p[n],y0-s*p[n+1]];
    c.fillStyle=colors.ice;c.fillRect(0,0,496,384);
    for(let i=-3;i<=3;i++) {
      path(c,[[x0+100*i*s,0],[x0+100*i*s,384]],colors.grid,2);
      path(c,[[0,y0+100*i*s],[496,y0+100*i*s]],colors.grid,2);
    }
    const grip=[x0-50*s*hand,y0-.3*100*s];
    c.beginPath();c.arc(...grip,2.5*100*s,Math.PI,Math.PI*2);
    c.strokeStyle="#bfced8";c.setLineDash([6,8]);c.lineWidth=2;c.stroke();c.setLineDash([]);
    const p=points[index],tip=pos(p,0),puck=pos(p,2);
    for(let k of [0,2]) {
      for(let i=Math.max(1,index-span+1);i<=index;i++){
        c.globalAlpha=.74*(1-(index-i)/span);
        path(c,[pos(points[i-1],k),pos(points[i],k)],k===0?colors.blade:colors.ink,k===0?7:4);
      }
    }
    c.globalAlpha=1;
    point(c,[x0,y0],32,colors.blue,"white",4);point(c,[x0,y0-8],14,"#e6f3ff",colors.blue,3);
    path(c,[grip,tip],colors.blade,7);point(c,tip,8,colors.blade,"white",2);
    if(touch)point(c,puck,17,null,colors.dash,5);
    point(c,puck,11,colors.ink,"white",3);
    if(ended)text(c,"Clip ended",476,360,"#536b81","right");
    else if(Math.abs(puck[0]-248)>246||puck[1]<0||puck[1]>384)text(c,"Puck out of view",478,360,"#536b81","right");
    else if(touch)text(c,"Contact",478,360,"#b04c15","right");
  }
  function markers(v){return {impact:v.impact,project:v.early.length?v.estimate:-1,leave:v.last,end:v.score>0?v.score:v.samples.length};}
  function render(n) {
    const r=rows[id],v=r[model];
    step=clamp(Math.round(n),1,v.samples.length);
    $("time").value=step;$("stamp").value=(step*10)+" ms";
    for(const [name,k] of Object.entries(markers(v))) {
      $(name).disabled=k<1;
      $(name).classList.toggle("active",k===step);
    }
    rink(v);
    hands($("human"),r.human,Math.min(25,Math.floor(step*.3)),r.hand,9,false,step*.3>25);
    hands($("arm"),v.samples.map(t=>t.slice(8,12)),step-1,r.hand,30,v.samples[step-1][12]>0,false);
    $("pace").textContent=speed(v.samples[step-1][3]);
    $("before").disabled=step<=1;$("after").disabled=step>=v.samples.length;
  }
  function pause() {
    if(raf)cancelAnimationFrame(raf);
    raf=0;last=null;$("play").textContent="Play";
  }
  function play(t) {
    if(last!==null)clock+=Math.min(120,t-last)*Number($("rate").value)/10;
    last=t;
    render(clock);
    if(step===rows[id][model].samples.length)pause();
    else raf=requestAnimationFrame(play);
  }
  function jump(n){pause();render(n);}
  function show(i) {
    pause();
    id=menu.includes(i)?i:menu[0];
    const r=rows[id],v=r[model],good=v.flags[0],released=v.last>0;
    $("bot").textContent=label[model];
    $("which").value=String(id);
    $("verdict").dataset.good=good?"yes":"no";
    $("verdict").textContent=good?(v.flags[8]?"High corner":v.flags[5]?"Quick, hard goal":"Goal"):(released?"Miss":"No goal");
    const drift=v.early.length&&released&&v.last>v.estimate;
    $("reason").textContent=drift?
      "The last touch came "+(v.last-v.estimate)*10+" ms after the early estimate.":
      v.score>0?"The game recorded a goal at "+(v.score*10)+" ms.":released?"The puck left the blade but never triggered a goal in this clip.":"No qualifying release was recorded.";
    $("result").textContent=v.early.length?"Early estimate · "+(v.aimed?"on":"off"):"No early estimate";
    $("power").textContent=released?speed(v.pace):"—";
    $("delay").textContent=released?(v.last-v.swing)*10+" ms":"—";
    $("time").max=v.samples.length;
    $("old").href="../drive/practice.html?start="+(id+1);
    const u=new URL(location.href);
    u.searchParams.set("start",id+1);u.searchParams.set("model",model);u.searchParams.set("filter",filter);
    try{history.replaceState(null,"",u);}catch{}
    render(v.samples.length);
  }
  function reset() {
    const current=rows.filter(r=>r[model].flags[0]).length;
    $("aggregate").firstElementChild.textContent=current+" / "+rows.length;
    const compareSnap=["snap","glide"].includes(model);
    $("filter").querySelector('[value=gain]').textContent=compareSnap?"Snap gained a quick goal":"Drive gained a quick goal";
    $("filter").querySelector('[value=loss]').textContent=compareSnap?"Drive kept a quick goal":"Pulse kept a quick goal";
    for(const q of Array.from($("filter").options)){
      q.disabled=!rows.some(r=>tests[q.value](r[model],r))||(["gain","loss"].includes(q.value)&&model==="linear");
    }
    if($("filter").selectedOptions[0].disabled)filter="all";
    $("filter").value=filter;
    menu=rows.flatMap((r,i)=>tests[filter](r[model],r)?[i]:[]);
    $("which").replaceChildren(...menu.map(i=>new Option("#"+(i+1)+" · G0"+rows[i].game+" · "+(rows[i].hand>0?"Right":"Left"),String(i))));
    show(id);
  }
  $("model").value=model;$("filter").value=filter;
  $("model").onchange=e=>{model=e.target.value;reset();};
  $("filter").onchange=e=>{filter=e.target.value;reset();};
  $("which").onchange=e=>show(Number(e.target.value));
  for(const [k,d] of [["prev",-1],["next",1]])$(k).onclick=()=>show(menu[(menu.indexOf(id)+d+menu.length)%menu.length]);
  for(const name of ["impact","project","leave","end"])$(name).onclick=()=>jump(markers(rows[id][model])[name]);
  $("play").onclick=()=>{
    if(raf)return pause();
    clock=step<rows[id][model].samples.length?step:1;
    raf=requestAnimationFrame(play);
    $("play").textContent="Pause";
  };
  $("time").oninput=e=>jump(Number(e.target.value));
  $("before").onclick=()=>jump(step-1);$("after").onclick=()=>jump(step+1);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
  $("missing").hidden=true;$("lab").hidden=false;reset();
})();
