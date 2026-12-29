/* global escaping */
"use strict";
(() => {
  const get = id => document.getElementById(id);
  const names = ["Active", "Exit", "Lanes"];
  const keys = ["A", "D", "W", "S", "Shift", "Ctrl", "Brake"];
  const colours = ["#008b80", "#e79219", "#ea465e"];
  const lines = ["#065b59", "#904c17", "#9f1839"];
  const ink = "#122f48";
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(x, lo));
  const initial = new URLSearchParams(location.search);
  let index = initial.get("rush") === "2" ? 1 : 0;
  let frame = 0, end = 0, handle = null, previous = 0, fresh = true;
  const panels = names.map((name, i) => {
    const el = get("p" + i);
    const labels = keys.map(key => {
      const label = document.createElement("kbd");
      label.textContent = key;
      el.querySelector(".inputs").append(label);
      return label;
    });
    return {labels, ctx: el.querySelector("canvas").getContext("2d"),
      speed:el.querySelector(".speed"), gap:el.querySelector(".gap")};
  });

  function decode(value) {
    const bytes = Uint8Array.from(atob(value), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Array.from({length:bytes.length/48}, (_, i) =>
      Array.from({length:24}, (v, j) => view.getInt16(48*i+2*j, true)/100));
  }
  for (const rush of escaping) {
    for (const run of rush.runs) run.path = decode(run.frames);
  }

  function paint(panel, run, time) {
    const ctx = panel.ctx, path = run.path, k = Math.floor(time), blend = time-k;
    const a = path[k], b = path[Math.min(k + 1, end)];
    const at = a.map((v,j) => j === 22 ? v : v + (b[j] - v)*blend);
    const [x,z] = at;
    const px = at[18], pz = at[19];
    const cx = clamp(x*.75+px*.25,-15,15);
    const cz = clamp(z*.8+pz*.2, 24, 40.6);
    const unit = 51, X = u => 400 + (u-cx)*unit, Y = v => 350 - (v-cz)*unit;
    function line(x0,y0,x1,y1,stroke,w) {
      ctx.beginPath();ctx.lineWidth=w;ctx.strokeStyle=stroke;
      ctx.moveTo(x0,y0);ctx.lineTo(x1,y1);ctx.stroke();
    }
    function dot(x0,y0,r,c,stroke="",w=0) {
      ctx.beginPath();ctx.arc(x0,y0,r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();
      if (stroke) {ctx.strokeStyle=stroke;ctx.lineWidth=w;ctx.stroke();}
    }
    ctx.fillStyle="#d2e2ee";ctx.fillRect(0,0,800,700);
    ctx.lineJoin="round";ctx.lineCap="round";
    ctx.save();ctx.beginPath();
    ctx.roundRect(X(-22.5),Y(46.5),45*unit,93*unit,13.5*unit);
    ctx.lineWidth=9;ctx.strokeStyle="#8aa3ba";ctx.fillStyle="#f4faff";
    ctx.fill();ctx.stroke();ctx.clip();
    for (let m=22; m<48; m+=2) line(0,Y(m),800,Y(m),"#e6f1f8",1.5);
    for (let m=-22; m<23; m+=2) line(X(m),0,X(m),700,"#e6f1f8",1.5);
    for (const flip of [-1,1]) {
      dot(X(9*flip),Y(31.5),4.4*unit,"transparent","#f5cbd2",3);
      dot(X(9*flip),Y(31.5),7,"#edb0bd");
    }
    const front=Y(40.26);
    ctx.beginPath();ctx.arc(X(0),front,2.54*unit,0,Math.PI);
    ctx.fillStyle="#cdeefa";ctx.fill();
    ctx.strokeStyle="#f1aeb9";ctx.lineWidth=3;ctx.stroke();
    line(0,front,800,front,"#efb1bb",3);
    ctx.beginPath();ctx.roundRect(X(-1.67),Y(41.56),3.34*unit,1.34*unit,9);
    ctx.fillStyle="#e4ebef";ctx.fill();ctx.strokeStyle="#c6324a";ctx.lineWidth=5;ctx.stroke();
    for (let i=-1.36;i<1.46;i+=.35) line(X(i),Y(41.43),X(i),Y(40.41),"#bfcbd6",2);
    line(X(-1.65),front,X(1.65),front,"#c6324a",5);
    ctx.restore();
    // Follow the sampled trajectory for two seconds.
    const first=Math.max(1, k-50);
    for (let i=first;i<=k;i++) {
      ctx.globalAlpha=.10+.58*(i-first)/Math.max(1,k-first);
      line(X(path[i-1][0]),Y(path[i-1][1]),X(path[i][0]),Y(path[i][1]),colours[0],8);
      line(X(path[i-1][18]),Y(path[i-1][19]),X(path[i][18]),Y(path[i][19]),ink,2.5);
    }
    ctx.globalAlpha=1;
    function skater(j) {
      const i=j*6, bx=X(at[i]), by=Y(at[i+1]);
      const tx=X(at[i+2]), ty=Y(at[i+3]), r=j===1?22:18;
      line(bx,by,tx,ty,"#fff",9);
      line(bx,by,tx,ty,lines[j],5);
      dot(tx,ty,6,lines[j],"white",2);
      ctx.save();
      ctx.translate(bx,by);ctx.rotate(Math.atan2(at[i+4],at[i+5]));
      if (j===0) dot(0,0,30,"#00a48d13",colours[0],2.5);
      if (j===1) {
        line(-30,8,-22,-10,lines[1],10);line(30,8,22,-10,lines[1],10);
      }
      dot(0,0,r+2,lines[j],"white",3);
      dot(0,-2,r-2,colours[j]);
      ctx.beginPath();ctx.moveTo(-7,-5);ctx.lineTo(0,-15);ctx.lineTo(7,-5);
      ctx.fillStyle="#fff";ctx.fill();ctx.restore();
    }
    skater(1);skater(2);skater(0);
    if (X(px)>16 && X(px)<784 && Y(pz)>16 && Y(pz)<684) {
      dot(X(px),Y(pz),10,"#081523","#fff",3.5);
    } else {
      const angle=Math.atan2(Y(pz)-350,X(px)-400);
      const len=Math.min(365/Math.abs(Math.cos(angle)),315/Math.abs(Math.sin(angle)));
      ctx.save();
      ctx.translate(400+len*Math.cos(angle),350+len*Math.sin(angle));ctx.rotate(angle);
      dot(0,0,12,"#081523","#fff",4);
      ctx.beginPath();ctx.moveTo(15,-9);ctx.lineTo(26,0);ctx.lineTo(15,9);
      ctx.fillStyle="#081523";ctx.fill();ctx.restore();
    }
    ctx.fillStyle="#ffffffdd";ctx.beginPath();ctx.roundRect(18,630,166,52,12);ctx.fill();
    line(33,655,33+2*unit,655,ink,4);
    for (const u of [33,33+2*unit])line(u,648,u,662,ink,4);
    ctx.font="bold 21px system-ui";ctx.fillStyle=ink;ctx.fillText("2m",145,663);
    panel.speed.textContent=at[20].toFixed(1)+" m/s";
    panel.gap.textContent=at[21].toFixed(1)+" m to puck";
    panel.labels.forEach((el,i)=>el.classList.toggle("on",Boolean(at[22] & (1<<i))));
  }

  function render() {
    const rush=escaping[index];
    panels.forEach((panel,i)=>paint(panel,rush.runs[i],frame));
    const t=(frame-50)/25;
    get("tick").textContent=(rush.first/100+t).toFixed(2)+" s";
    get("status").textContent="D03  ·  Leg "+rush.leg+"   /   "+(Math.abs(t)<.01 ? "First skating change" :
      Math.abs(t).toFixed(2)+" s "+(t<0?"before":"after")+" first change");
    get("seek").value=Math.round(frame);
    get("seek").setAttribute("aria-valuetext",get("tick").textContent);
  }
  function pause(){
    if(handle!==null)cancelAnimationFrame(handle);
    handle=null;
    get("play").textContent=fresh?"Play rush":frame>=end?"Replay":"Play";
  }
  function jump(n) {
    fresh=false;frame=clamp(n,0,end);pause();render();
  }
  function advance(now){
    const delta=Math.min(.12,(now-previous)/1000);previous=now;
    frame=Math.min(end,frame+25*delta*Number(get("rate").value));
    render();
    if (frame>=end)pause();
    else handle=requestAnimationFrame(advance);
  }
  function toggle(){
    if(handle!==null){pause();return;}
    if(fresh||frame>=end)frame=0;
    fresh=false;previous=performance.now();
    get("play").textContent="Pause";
    handle=requestAnimationFrame(advance);
  }
  function select(i) {
    index=i;fresh=true;pause();
    const runs=escaping[index].runs;
    end=Math.min(...runs.map(r=>r.path.length))-1;get("seek").max=end;
    frame=index?174:112;
    get("r1").setAttribute("aria-pressed",String(index===0));
    get("r2").setAttribute("aria-pressed",String(index===1));
    get("headline").textContent=index?"The shorter escape catches up first":"A wider turn gets the skater moving";
    get("notes").textContent=index?
      "Lanes builds speed first but takes a longer route. Exit reaches the puck’s vicinity 3.33 seconds sooner. Active stays pinned through the end of the shift.":
      "Active holds forward into the goalie. Exit backs up, then tries the same lane again. Lanes gives itself room to turn and gets back within reach of the play about 12 seconds earlier than Active.";
    const body=get("numbers");body.replaceChildren();
    runs.forEach((r,i)=>{
      const tr=document.createElement("tr"),th=document.createElement("th");
      th.scope="row";th.textContent=names[i];tr.append(th);
      for (const key of ["net","regain","near"]) {
        const td=document.createElement("td");
        td.textContent=r[key]===null?"—":(r[key]/100).toFixed(2)+" s";
        if (r[key]===Math.min(...runs.map(q=>q[key]??Infinity))) td.className="low";
        tr.append(td);
      }
      body.append(tr);
    });
    render();
  }
  get("play").onclick=toggle;
  get("back").onclick=()=>jump(Math.round(frame)-1);
  get("step").onclick=()=>jump(Math.round(frame)+1);
  get("choice").onclick=()=>jump(50);
  get("r1").onclick=()=>select(0);get("r2").onclick=()=>select(1);
  get("seek").oninput=e=>jump(Number(e.target.value));
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
  select(index);
})();
