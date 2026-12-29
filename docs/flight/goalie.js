"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const attack = Boolean(window.PHL_ATTACK);
  const plays = attack ? window.PHL_ATTACK : window.PHL_KEEPER;
  const names = ["Drive","Finish","Wait 25%"];
  const initialRow = attack ? 203 : 229;
  const query = new URLSearchParams(location.search);
  const sides = ["left","right"];
  const net = 40.25924;
  let row, choices, tracks, view, tick, comparing=false, frame = 0, since = 0;
  const time = $("time");
  const fmt = v => (v >= 0 ? v : "−" + Math.abs(v)) + " ms";
  function verdict(q) {
    if (q.direct) return "Direct goal";
    if (q.goal >= 0) return "Other goal";
    if (attack && q.release<0) return q.first<0?"No swing":"No shot";
    if (q.result === "keeper") return q.target ? "Saved" : "Goalie touch";
    return ({none:"No shot",iron:"Post",blocked:"Blocked",wide:"Wide",plane:"No trigger",timeout:"Unresolved"})[q.result];
  }
  function unpack(q) {
    const buf = new Array(11).fill(0), p = [];
    for (let t = 0; t < q.track.length; t += 12) {
      const xy = buf.map((v,j) => (buf[j] = v + q.track[t+j])/100);
      p.push(xy.concat(q.track[t+11]));
    }
    return p;
  }
  function result(j) {
    const q=choices[j];
    return q.goal>=0?q.goal:q.end>=0?q.end:tracks[j].length-1;
  }
  function camera() {
    let x0=-3.4, x1=3.4, z0=net-4.9, z1=net+1.75;
    for (let j=0;j<2;j++) {
      // Keep the exact same scale and orientation on both sides of the screen.
      for (const p of tracks[j].slice(0,1+Math.max(comparing?0:tick,result(j)))) {
        for (let k=0;k<10;k+=2) {
          x0=Math.min(x0,p[k]-.82); x1=Math.max(x1,p[k]+.82);
          z0=Math.min(z0,p[k+1]-.85); z1=Math.max(z1,p[k+1]+.85);
        }
      }
    }
    return [(x0+x1)/2,(z0+z1)/2,Math.min(990/(x1-x0),728/(z1-z0))];
  }
  function draw(j) {
    const id=sides[j], q=choices[j], pts=tracks[j], i=comparing?result(j):Math.min(pts.length-1,tick);
    const p=pts[i], gc=$(id+"Ice").getContext("2d");
    const [mx,mz,scale]=view, x=u=>500+(u-mx)*scale, y=u=>370+(mz-u)*scale;
    const compact=$(id+"Ice").clientWidth<320;
    const orange="#df601a", green="#088a76", blue="#1467ac", red="#c6465d", ink="#102338";
    function circle(u,v,r,c,b,w=2) {
      gc.beginPath();gc.arc(x(u),y(v),r,0,2*Math.PI);
      if(c){gc.fillStyle=c;gc.fill();}
      if(b){gc.strokeStyle=b;gc.lineWidth=w;gc.stroke();}
    }
    function line(u,v,a,b,c,w=3) {
      gc.beginPath();gc.moveTo(x(u),y(v));gc.lineTo(x(a),y(b));
      gc.strokeStyle=c;gc.lineWidth=w;gc.stroke();
    }
    function trail(k,c,w,begin) {
      gc.beginPath();
      pts.slice(begin,i+1).forEach((z,a)=>a?gc.lineTo(x(z[k]),y(z[k+1])):gc.moveTo(x(z[k]),y(z[k+1])));
      gc.strokeStyle=c;gc.lineWidth=w;gc.stroke();
    }
    gc.fillStyle="#eff8fd";gc.fillRect(0,0,1000,740);
    gc.lineCap=gc.lineJoin="round";
    gc.fillStyle="#d6edfa";gc.strokeStyle="#85c6e7";gc.lineWidth=3;
    gc.beginPath();gc.ellipse(x(0),y(net),scale*3.1,scale*2.5,0,0,Math.PI);gc.fill();gc.stroke();
    gc.fillStyle="#ccdce6";gc.strokeStyle=red;gc.lineWidth=5;
    gc.beginPath();gc.roundRect(x(-1.719),y(net+.97),3.438*scale,.97*scale,6);gc.fill();gc.stroke();
    line(-40,net,40,net,"#d24f66",2.5);
    for (const u of [-1.719,1.719]) circle(u,net,Math.max(7,.085*scale),red);
    gc.setLineDash([7,8]);
    trail(4,"#559dd7",4,0);
    circle(pts[0][4],pts[0][5],Math.max(19,scale*.41),null,"#5292c8",2);
    gc.setLineDash([]);
    const start=Math.max(0,i-33);
    trail(6,"#75bada",3,start);trail(2,"#46b49a",5,start);
    function actor(b,s,col,r,label) {
      const radius=Math.max(r*scale,compact?32:21);
      line(p[b],p[b+1],p[s],p[s+1],col,7);
      circle(p[s],p[s+1],9,col,"white",2);
      circle(p[b],p[b+1],radius,col,"white",3);
      gc.font="bold "+Math.round(radius*1.05)+"px system-ui";gc.fillStyle="#fff";
      gc.textAlign="center";gc.textBaseline="middle";gc.fillText(label,x(p[b]),y(p[b+1]));
    }
    actor(4,6,blue,.43,"G"); actor(8,2,green,.37,"S");
    trail(0,orange,compact?7:5,0);
    for(let n=0;n<=i;n+=3)circle(pts[n][0],pts[n][1],4,orange);
    if(q.release>=0 && i>=q.release)circle(pts[q.release][0],pts[q.release][1],7,orange,"#fff",2);
    if(p[11])circle(p[0],p[1],compact?27:21,null,orange,4);
    circle(p[0],p[1],compact?16:12,ink,"white",3);
    $(id+"Height").textContent=p[10].toFixed(2)+" m";
    if(comparing||tick>=pts.length-1) {
      gc.fillStyle="rgba(255,255,255,.86)";gc.fillRect(16,compact?648:668,compact?300:173,compact?80:56);
      gc.fillStyle=ink;gc.textAlign="left";gc.font=compact?"bold 49px system-ui":"bold 27px system-ui";gc.fillText(fmt((i+1-row.start)*10),29,696);
    }
  }
  function show(at) {
    comparing=false;
    tick = Math.min(Number(time.max)-1,Math.max(0,at));
    time.value=tick+1;
    $("end").classList.remove("active");
    view=camera();
    $("stamp").textContent=fmt((tick+1-row.start)*10);
    draw(0);draw(1);
  }
  function compare() {
    pause();comparing=true;
    tick=Math.max(result(0),result(1));
    time.value=tick+1;
    $("stamp").textContent="Results";
    $("end").classList.add("active");
    view=camera();
    draw(0);draw(1);
  }
  function pause() {
    if(frame)cancelAnimationFrame(frame);
    frame=0;$("play").textContent="Play";
  }
  function jump(t) {pause();show(t);}
  function animate(now) {
    const steps=Math.floor((now-since)*Number($("rate").value)/10);
    if(steps>0) {show(tick+steps);since+=steps*10/Number($("rate").value);}
    if(tick+1>=Number(time.max))return pause();
    frame=requestAnimationFrame(animate);
  }
  function rebuild() {
    pause();
    const ids=sides.map(side=>Number($(side).value));
    if(attack)sides.forEach((s,i)=>{$(s).dataset.last=String(ids[i]);});
    choices=ids.map(i=>row.arms[i]);
    tracks=choices.map(unpack);
    time.max=Math.max(...tracks.map(p=>p.length));
    sides.forEach((id,j)=>{
      const q=choices[j], release=q.release;
      $(id+"Title").textContent=attack?names[ids[j]]:(row.pick===ids[j]?"Drive’s pick":"Alternative")+" · "+ids[j];
      $(id+"Result").textContent=verdict(q);
      $(id+"Result").dataset.tone=q.goal>=0?"goal":q.result==="keeper"?"save":"";
      $(id+"Time").textContent=release<0?"—":fmt((release+1-row.start)*10);
      $(id+"Speed").textContent=release<0?"—":q.speed.toFixed(1)+" m/s";
      $(id+"Touch").disabled=release<0;
      if(attack) {
        const elapsed=release+1-q.first;
        $(id+"Time").textContent=release<0||q.first<0||elapsed<=0?"—":fmt(elapsed*10);
        $(id+"Ice").setAttribute("aria-label",names[ids[j]]+", overhead view of the puck, shooter and goalie");
      }
    });
    if (attack) {
      const starts=choices.map(q=>q.first).filter(t=>t>=0);
      $("request").disabled=!starts.length;
      $("reason").textContent="G"+row.game+" · "+row.distance.toFixed(1)+" m to net"+
        (ids.includes(0)&&ids.includes(1)?row.steady?" · Similar approach":" · Approach varies":"");
      $("reading").textContent=ids[0]===ids[1]?"Both sides show the same recording.":choices.map((q,j)=>{
        const name=names[ids[j]];
        const request=q.first<0?name+" never commits to a swing":name+" starts at "+fmt(10*q.first);
        if(q.goal>=0) return request+" and scores"+(q.direct&&q.corner?" in the top corner":q.direct&&q.placed?" near the edge":"")+" at "+fmt((q.goal+1)*10)+".";
        if(q.release>=0)return request+". The puck leaves at "+fmt((q.release+1)*10)+(q.result==="iron"?" and hits the frame.":q.result==="keeper"?" and reaches the goalie at "+fmt((q.end+1)*10)+".":".");
        return request+". No directed shot was recorded.";
      }).join(" ");
    } else {
    $("reason").textContent=row.steady?"Same start · "+row.distance.toFixed(1)+" m to goal":"Check reset · excluded from paired results";
    $("reading").textContent= row.row===229 && ids[0]===2 && ids[1]===0 ?
      "The goalie stops Drive’s 42.7 m/s shot. The alternative leaves 20 ms earlier, travels at 37.7 m/s and goes in at the far post. Watch the space on the right as the goalie moves left." :
      (ids[0]===ids[1]?"Both sides show the same recorded swing.":sides.map((id,j)=>{
        const name=j?"Right":"Left", q=choices[j];
        if(q.goal>=0) return name+" scores at "+fmt((q.goal+1-row.start)*10)+(q.direct&&q.result==="plane"?" after the puck crossed the goal line.":".");
        if(q.result==="keeper")return "The goalie touches the "+id+" shot at "+fmt((q.end+1-row.start)*10)+".";
        if(q.release>=0)return name+" releases at "+fmt((q.release+1-row.start)*10)+".";
        return name+" has no clean shot.";
      }).join(" "))+" Times are relative to the first swing request. Puck speed is measured along the ice at release.";
    }
    const q=new URLSearchParams({row:row.row,left:ids[0],right:ids[1]});
    if(location.protocol!=="file:")history.replaceState(null,"","?"+q);
    compare();
  }
  function select(i,requested=false) {
    const which=$("which");
    which.selectedIndex=(i+plays.length)%plays.length;
    row=plays[which.selectedIndex];
    // A useful comparison, chosen in hindsight and labeled as such.
    const best=row.arms.findIndex(q=>q.direct!==row.arms[row.pick].direct);
    const intended=attack ? [0,1] : [row.pick,best>=0?best:(row.pick+1)%16];
    sides.forEach((id,j)=>{
      const menu=$(id), val=query.get(id);
      menu.replaceChildren(...row.arms.map((q,n)=>new Option(attack?names[n]+" · "+verdict(q):n+" · "+verdict(q)+(n===row.pick?" ★":""),n)));
      const sameMenu=attack&&!requested&&menu.dataset.last!==undefined;
      menu.selectedIndex=sameMenu?Number(menu.dataset.last):requested && /^(?:[0-9]|1[0-5])$/.test(val)&&Number(val)<row.arms.length?Number(val):intended[j];
    });
    rebuild();
  }
  const which=$("which");
  which.replaceChildren(...plays.map((p,j)=>new Option("#"+p.row+" · "+p.distance.toFixed(1)+" m",j)));
  which.onchange=()=>select(which.selectedIndex);
  $("prev").onclick=()=>select(which.selectedIndex-1);
  $("next").onclick=()=>select(which.selectedIndex+1);
  if(!attack)$("restore").onclick=()=>select(which.selectedIndex);
  if(attack) {
    function filter() {
      const id=Number(which.value), mode=$("subset").value;
      const a=Number($("left").value), b=Number($("right").value);
      let count=0;
      for(const [i,p] of plays.entries()) {
        const l=p.arms[a], r=p.arms[b];
        const allowed=mode==="all" || (mode==="gain"&&l.goal<0&&r.goal>=0)
          || (mode==="loss"&&l.goal>=0&&r.goal<0)
          || (mode==="quick"&&(l.quickHard||r.quickHard))
          || (mode==="delay"&&r.first>=0&&l.first>=0&&r.first>l.first)
          || (mode==="miss"&&(l.first<0||r.first<0));
        which.options[i].disabled=!allowed;
        which.options[i].hidden=!allowed;
        if(allowed)count++;
      }
      $("count").textContent=count+" of "+plays.length+" plays";
      if(!count) {
        $("subset").value="all";
        filter();
        $("count").textContent="No matches · showing all";
      } else if(which.options[id].disabled)select(Array.from(which.options).findIndex(opt=>!opt.disabled));
    }
    function skip(step) {
      let j=which.selectedIndex;
      do {j=(j+step+plays.length)%plays.length;} while(which.options[j].disabled);
      select(j);
    }
    $("subset").onchange=filter;
    $("next").onclick=()=>skip(1);
    $("prev").onclick=()=>skip(-1);
    $("restore").onclick=()=>{
      $("subset").value="all";
      delete $("left").dataset.last;delete $("right").dataset.last;
      select(which.selectedIndex);filter();
    };
    sides.forEach(id=>$(id).addEventListener("change",()=>{rebuild();filter();}));
  }
  sides.forEach((id,j)=>{
    if(!attack)$(id).onchange=rebuild;
    $(id+"Touch").onclick=()=>jump(choices[j].release);
  });
  $("before").onclick=()=>jump(tick-1);$("after").onclick=()=>jump(tick+1);
  $("request").onclick=()=>jump(attack?Math.min(...choices.map(q=>q.first).filter(t=>t>=0))-1:row.start-1);
  $("end").onclick=compare;
  time.oninput=()=>jump(Number(time.value)-1);
  $("play").onclick=()=>{
    if(frame)return pause();
    if(comparing||tick+1===Number(time.max))show(0);
    $("play").textContent="Pause";since=performance.now();frame=requestAnimationFrame(animate);
  };
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey||["SELECT","INPUT"].includes(e.target.tagName))return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight") {
      e.preventDefault();jump(tick+(e.key==="ArrowLeft"?-1:1));
    }
  });
  window.addEventListener("resize",()=>{draw(0);draw(1);});
  const initial=plays.findIndex(p=>p.row===Number(query.get("row")||initialRow));
  select(initial===-1?plays.findIndex(p=>p.row===initialRow):initial,true);
})();
