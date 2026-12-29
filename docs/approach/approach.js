(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const drive = document.body.dataset.player === "drive";
  const labels = drive ? ["Human","Pulse","Drive"] : ["Human","Film","Pulse"];
  const original = window.PHL_APPROACH;
  const added = window.PHL_DRIVE;
  const rows = drive
    ? Array.isArray(original) && Array.isArray(added) && added.length === 317
      ? original.map(([game,front,dist,hand,lanes],i) =>
        [game,front,dist,hand,[lanes[0],lanes[2],added[i]]])
      : null
    : original;
  if (!Array.isArray(rows) || rows.length !== 317) {
    $("missing").textContent = "The recording file is missing. Reload or run python -m examples."+(drive ? "drive" : "pulse")+".web.";
    return;
  }
  const filters = {
    all: () => true,
    front: row => row[1],
    gain: row => row[4][2][7] && !row[4][1][7],
    loss: row => !row[4][2][5] && row[4][1][5],
    neither: row => !row[4][2][5] && !row[4][1][5],
  };
  const groups = Object.fromEntries(Object.keys(filters).map(k =>
    [k, rows.flatMap((row, i) => filters[k](row) ? [i] : [])]));
  const params = new URL(location.href).searchParams;
  let group = Object.hasOwn(filters, params.get("group")) ? params.get("group") : "all";
  let index = (Number(params.get("start")) || (drive ? 107 : 154)) - 1;
  let playhead = 0, raf = null, last = null;
  const clock = $("clock"), picker = $("which");
  const buttons = Array.from(document.querySelectorAll("[data-set]"));
  const lanes = [0,1,2].map(k => {
    const fields = ["Blade gap","Skating","Puck speed"].map(label => {
      const block = document.createElement("div"), val = document.createElement("b");
      block.append(val, label);
      $("facts"+k).append(block);
      return val;
    });
    return {fields, badge:$("badge"+k), ctx:$("ice"+k).getContext("2d")};
  });
  const ms = lane => lane[1] < 0 || lane[2] < 1 ? null : 10*(lane[2] - Math.floor((10*lane[1]+1)/3));
  const metric = lane => lane[5] ? (lane[6] ? "Projected edge" : "Projected on")
    : lane[4] ? "Projected off" : "No shot";
  function link() {
    const url = new URL(location.href);
    url.searchParams.set("start",index+1);
    if (group === "all") url.searchParams.delete("group");
    else url.searchParams.set("group",group);
    try { history.replaceState(null, "", url); } catch {}
  }
  function summary() {
    $("stats").replaceChildren();
    const ids = groups[group];
    for (const k of [1,2]) {
      const samples = ids.map(i => rows[i][4][k]);
      const tr = document.createElement("tr");
      const counts = [5,6,7].map(pos => samples.filter(s => s[pos]).length);
      counts.push(samples.filter(s => s[7] && ms(s)>0 && ms(s)<=180).length);
      for (const v of [labels[k], ...counts]) {
        const td = document.createElement("td");
        td.textContent = v;
        tr.append(td);
      }
      $("stats").append(tr);
    }
    $("headline").textContent = buttons.find(b => b.dataset.set === group).textContent + " · " + ids.length;
  }
  function chooseGroup(k) {
    group = k;
    for (const b of buttons) b.setAttribute("aria-pressed",b.dataset.set === k);
    picker.replaceChildren(...groups[group].map(i => {
      const row = rows[i];
      return new Option("#"+(i+1)+"  ·  "+(row[2]/10).toFixed(1)+" m  ·  "+(row[1] ? "Frontal" : "Angled"), i);
    }));
    summary();
    switchTo(groups[group].includes(index) ? index : groups[group][0]);
  }
  function switchTo(i) {
    index = i;
    picker.value = String(i);
    const [game, , , hand, data] = rows[i];
    const info = [];
    lanes.forEach(({badge}, k) => {
      if (!k) {
        badge.textContent = "G"+game+" · "+(hand>0 ? "Right" : "Left")+" hand";
        return;
      }
      const a = data[k];
      badge.parentElement.dataset.hit = String(!!a[5]);
      badge.textContent = metric(a) + (a[4] ? " · "+(a[3]/100).toFixed(1)+" m/s" : "");
      const delay = ms(a);
      const text = a[1] < 0 ? "no neural swing" :
        "swing at "+Math.round(a[1]*1000/30)+" ms" +
        (delay !== null && delay>0 ? ", strongest touch "+delay+" ms later" :
          delay === null ? ", no measured touch" : ", strongest touch before swing");
      info.push(labels[k]+" · "+text);
    });
    $("explain").textContent = info.join(".  ") + ".";
    playhead=0;
    last=null;
    link();
    render();
  }
  function cycle(dir) {
    const ids = groups[group];
    switchTo(ids[(ids.indexOf(index)+dir+ids.length)%ids.length]);
  }
  function draw(k, frame, lane, hand) {
    const {ctx:c, fields} = lanes[k];
    const t = lane[0], j = Math.min(frame,t.length-1), s = t[j];
    const point = (w,n) => [360+w[n]*0.108,407-w[n+1]*0.108];
    const disk = point(s,3), tip = point(s,0);
    function path(points, col, width, alpha=1) {
      c.globalAlpha = alpha;
      c.strokeStyle=col;
      c.lineWidth=width;
      c.lineJoin=c.lineCap="round";
      c.beginPath();
      points.forEach(([x,y], i) => i ? c.lineTo(x,y) : c.moveTo(x,y));
      c.stroke();
      c.globalAlpha=1;
    }
    function circle([x,y],r,fill,edge,width=2) {
      c.fillStyle=fill; c.strokeStyle=edge; c.lineWidth=width;
      c.beginPath(); c.arc(x,y,r,0,Math.PI*2); c.fill(); c.stroke();
    }
    c.fillStyle="#f7fcff";c.fillRect(0,0,720,500);
    for (let x=36;x<720;x+=108) path([[x,0],[x,500]],x===360 ? "#bcd0df" : "#dfebf2",2);
    for (let y=407;y>=0;y-=108) path([[0,y],[720,y]],"#dfebf2",2);
    if ($("trails").checked) {
      for (const x of [0,3]) {
        for (let i=Math.max(1,j-13);i<=j;i++) {
          path([point(t[i-1],x),point(t[i],x)],x ? "#ef7938" : "#029581",x ? 6:8,.9-.056*(j-i));
        }
      }
    }
    const pivot = [360-hand*54,375];
    path([pivot,tip],"#536d82",9,.80);
    circle(pivot,12,"#294762","#f7fcff",4);
    for (const x of [336,384]) path([[x,405],[x,449]],"#416079",14);
    circle([360,407],43,"#183b56","white",5);
    path([[346,402],[360,388],[374,402]],"#fff",6);
    circle(tip,17,"#fff","#064f52",5);
    circle(tip,12,s[2]>180 ? "#fff":"#4bddbc","#1db49b",3);
    // Once outside this camera an arrow indicates direction only.
    const scale=Math.min(1,342/Math.abs(disk[0]-360), 232/Math.abs(disk[1]-250));
    if (scale < 1) {
      const x=360+(disk[0]-360)*scale,y=250+(disk[1]-250)*scale;
      c.save();c.translate(x,y);c.rotate(Math.atan2(disk[1]-250,disk[0]-360));
      path([[-9,-9],[3,0],[-9,9]],"#da5b24",8);
      c.restore();
    } else {
      circle(disk,11,"#ff945a","#8a3417",4);
    }
    let tag = j<frame ? "Clip ended" : "";
    if (!tag && k && lane[1]>=0 && j>=lane[1] && j<lane[1]+9) tag="Swing";
    if (j===frame && k && lane[2]>0 && Math.round(lane[2]*.30)===j) tag="Contact";
    if (tag) {
      c.fillStyle="#112e45"; c.font="bold 24px system-ui";c.textAlign="left";
      c.fillText(tag,20,36);
    }
    fields[0].textContent=(Math.hypot(s[0]-s[3],s[1]-s[4],s[2]-s[5])/1000).toFixed(2)+" m";
    fields[1].textContent=(s[6]/1000).toFixed(1)+" m/s";
    fields[2].textContent=(s[7]/1000).toFixed(1)+" m/s";
  }
  function render() {
    const j = Math.min(25,Math.max(0,Math.floor(playhead)));
    clock.value = j;
    $("timestamp").textContent = "Frame "+(j+1)+" / 26  ·  "+Math.round(j*1000/30)+" ms";
    rows[index][4].forEach((lane,k) => draw(k,j,lane,rows[index][3]));
  }
  function tick(now) {
    if (last!==null) playhead += Math.min(120,now-last)*.030*Number($("rate").value);
    last=now;
    if (playhead>=29) playhead=0;
    render();
    raf=requestAnimationFrame(tick);
  }
  function pause() {
    cancelAnimationFrame(raf);
    raf=last=null;
    $("play").textContent = "Play";
  }
  function toggle() {
    if (raf!==null) {pause();return;}
    if (playhead>=25) playhead=0;
    $("play").textContent="Pause";
    raf=requestAnimationFrame(tick);
  }
  function seek(j) {
    pause();
    playhead=Math.min(25,Math.max(0,j));
    render();
  }
  picker.onchange = () => switchTo(Number(picker.value));
  for (const b of buttons) b.onclick = () => chooseGroup(b.dataset.set);
  $("prior").onclick = () => cycle(-1);
  $("forward").onclick = () => cycle(1);
  $("play").onclick = toggle;
  $("prev").onclick = () => seek(+clock.value-1);
  $("next").onclick = () => seek(+clock.value+1);
  $("trails").onchange = render;
  clock.oninput = () => seek(+clock.value);
  document.addEventListener("keydown", e => {
    if (e.target.matches("button,input,select,a") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key==="ArrowLeft") seek(+clock.value-1);
    else if (e.key==="ArrowRight") seek(+clock.value+1);
    else if (e.code==="Space") toggle();
    else return;
    e.preventDefault();
  });
  document.addEventListener("visibilitychange", () => { if(document.hidden) pause(); });
  chooseGroup(group);
  $("missing").hidden=true;
  $("study").hidden=false;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) toggle();
})();
