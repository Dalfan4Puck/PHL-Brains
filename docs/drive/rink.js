(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const linkTrials = Boolean(window.LINK_GAMES);
  const routes = Boolean(window.ROUTE_GAMES);
  const flow = linkTrials || routes || Boolean(window.FLOW_GAMES);
  const data = window.LINK_GAMES || window.ROUTE_GAMES || window.FLOW_GAMES || window.DRIVE_GAMES;
  if (!data || data.clips.length !== (linkTrials?15:routes?26:flow?20:5)) {
    $("loading").textContent = "Could not load the recordings. Reload this page.";
    return;
  }
  const {net,half,height} = data;
  const canvas = $("ice"), c = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  const goal = $("net").getContext("2d");
  const url = new URL(location.href);
  const colors = ["#1973d2","#dd3949"];
  const fmt = v => v.toFixed(1)+" m/s";
  const scored = q => q && (q.result==="goal" || Number.isInteger(q.scoredTick));
  function labelShot(q) {
    if (!q) return "No shot";
    if (scored(q)) return "Goal";
    if (q.result==="keeper") return q.onTarget ? "Saved" : "Goalie touch";
    return ({goal:"Goal",iron:"Post",blocked:"Blocked",wide:"Wide",plane:"No trigger",timeout:"Unresolved"})[q.result] || "Other";
  }
  function lines(q) {
    if (!q) return "The swing ended without a directed shot in the next half second.";
    if (Number.isInteger(q.scoredTick)) {
      return "Goal from "+q.depth.toFixed(1)+" m. The puck crossed at "+q.xy[1].toFixed(2)+" m. The goal registered "+(10*(q.scoredTick-q.end))+" ms later.";
    }
    const path=q.xy? (q.result==="goal" ? "The puck crossed at " : "Projected height was ")+q.xy[1].toFixed(2)+" m. " : "";
    return labelShot(q)+". "+path+"Released "+q.depth.toFixed(1)+" m from the goal line.";
  }
  // Keep each measured attempt, including misses. Open on the goal.
  const opts = linkTrials ? data.clips.map((clip,i)=>{
    const result=labelShot(clip.shot);
    return [i,clip.bar!=null ? "Off the bar · Goal" : "Leg "+clip.shift+" · "+result,result];
  }) : flow ? (routes?data.clips.map((_,i)=>i):[5,2,15,4,6,0,1,3,7,8,9,10,11,12,13,14,16,17,18,19]).map(i=>{
    const clip=data.clips[i];
    const name=routes ? {snap:"Snap",smooth:"Finish",coach:"Coach",course:"Course",finish:"Original"}[clip.style] : clip.style==="active"?"Active":"Smooth";
    return [i,name+" · "+labelShot(clip.shot),labelShot(clip.shot)];
  }) : [
    [4,"High finish","Goal"],
    [3,"Above the bar","Off target"],
    [2,"In traffic","No shot"],
    [1,"Far side","Saved"],
    [0,"Low middle","Saved"]
  ];
  const cameras = Array.from(document.querySelectorAll("[data-view]"));
  let view = url.searchParams.get("view");
  if (!cameras.some(b => b.dataset.view===view)) view = "zone";
  let active, play, first, last, now, frame, team, sign;
  let raf=0, previous=0, trail=true, wait=0;
  const plays = data.clips.map(row => ({...row, track:row.track.map(q=>q.map(a=>a*.001))}));
  const buttons = opts.map(([index,name,outcome],i) => {
    const button=document.createElement("button");
    const q=plays[index];
    for (const [tag,value] of [
      ["span",q.start+"  /  "+(q.swing/100).toFixed(2)+" s"],
      ["b",name],["small",flow?(q.shot ? fmt(q.shot.speed)+" · "+q.shot.depth.toFixed(1)+" m":"No release"):outcome+(q.shot ? " · "+fmt(q.shot.speed) : "")]]) {
      const label=document.createElement(tag);
      label.textContent=value;
      button.append(label);
    }
    button.onclick=()=>{
      choose(i);
      if (linkTrials && !raf && matchMedia("(prefers-reduced-motion: reduce)").matches) seek(play.swing-first);
    };
    $("shots").append(button);
    return button;
  });
  function path(ctx,points,color,width=1,fill=null) {
    ctx.beginPath();
    let pen=false;
    for (const p of points) {
      if (!p) {pen=false;continue;}
      if (pen) ctx.lineTo(p[0],p[1]); else ctx.moveTo(p[0],p[1]);
      pen=true;
    }
    if (fill) {ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
    if (width>0) {ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin=ctx.lineCap="round";ctx.stroke();}
  }
  function disk(ctx,p,r,color,edge=null,width=2,ry=r) {
    if (!p || r<=0) return;
    ctx.beginPath();ctx.ellipse(p[0],p[1],r,ry,0,0,Math.PI*2);
    ctx.fillStyle=color;ctx.fill();
    if (edge) {ctx.strokeStyle=edge;ctx.lineWidth=width;ctx.stroke();}
  }
  function label(ctx,x,y,msg,size,color,align="center") {
    ctx.font="700 "+size+"px system-ui,sans-serif";ctx.fillStyle=color;ctx.textAlign=align;
    ctx.textBaseline="middle";ctx.fillText(msg,x,y);
  }
  function makeLens(q) {
    if (view==="zone") {
      // Track the carrier while leaving the goal in view for the full release.
      const depth=Math.max(13.2,net+3.2-sign*q[8]+3.2);
      const scale=(h-18)/depth;
      const axis=q[6]*.56;
      return (x,y,z)=>[w/2+sign*(x-axis)*scale,9+(net+3.2-sign*z)*scale-.55*scale*y,scale];
    }
    const [sx,,sz,fx,fz]=q.slice(6,11);
    if (view==="hands") return (x,y,z)=>{
      const dx=x-sx,dz=z-sz;
      return [w/2+178*(dx*fz-dz*fx),h*.803-178*(dx*fx+dz*fz)-40*y,178];
    };
    // Eye height and pitch are estimates. In Link's optional look-to-net
    // view turn up to 56 degrees from the body, fading out behind the skater.
    let vx=fx, vz=fz;
    if(linkTrials && $("look").checked){
      const dx=-sx, dz=sign*net-sz, len=Math.max(1.6, Math.hypot(dx,dz));
      const across=(dx*fz-dz*fx)/len;
      const angle=across*.98*Math.max(0,Math.min(1,1+(dx*fx+dz*fz)/len));
      const c=Math.cos(angle), s=Math.sin(angle);
      vx=c*fx+s*fz; vz=c*fz-s*fx;
    }
    const theta=.53, cs=Math.cos(theta), sn=Math.sin(theta);
    return (x,y,z)=>{
      const dx=x-sx,dz=z-sz;
      const side=dx*vz-dz*vx, ahead=dx*vx+dz*vz+.24, below=2.02-y;
      const depth=ahead*cs+below*sn;
      if (depth<.24) return null;
      const scale=498/depth;
      return [w/2+side*scale,h*.493+(below*cs-ahead*sn)*scale,scale];
    };
  }
  function rink(project) {
    c.fillStyle="#f5fbff";c.fillRect(0,0,w,h);
    const at=(x,z,y=0)=>project(sign*x,y,sign*z);
    const line=(points,color,t=2,fill=null)=>path(c,points.map(p=>at(...p)),color,t,fill);
    const seq=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(i/n));
    if (view==="hands") {
      for(let i=-4;i<=4;i++){
        const x=w/2+178*i, y=h*.803+178*i;
        path(c,[[x,0],[x,h]],i ? "#dceaf4":"#bfdaed",2);
        path(c,[[0,y],[w,y]],"#dceaf4",2);
      }
      return;
    }
    const arc=(x,z,r,from=0,to=Math.PI*2)=>seq(120,i=>[x+Math.cos(from+(to-from)*i)*r,z+Math.sin(from+(to-from)*i)*r]);
    const cross=(z,color,t)=>line(seq(102,u=>[u*44-22,z]),color,t);
    if (view==="eyes") {
      c.fillStyle="#a5c3d9"; c.fillRect(0,0,w,Math.max(0,h*.493-498*Math.tan(.53)));
    }
    for(let i=-10;i<11;i++) line(seq(76,u=>[2*i,46-76*u]),"#e2eef5",1.1);
    for(let z=-25;z<47;z+=2) cross(z,"#e2eef5",1.1);
    cross(15,"#8ebfdf",6);cross(0,"#dab0bc",4);
    for(const x of [-10,10]) {
      line(arc(x,31,6),"#f0a8ad",2.4);
      line(arc(x,31,.38),"#e98189",2,"#e98189");
    }
    const boards=[...seq(36,u=>[-22.5,u*63-30]),...arc(-9,33,13.5,Math.PI,Math.PI/2),...seq(16,u=>[18*u-9,46.5]),...arc(9,33,13.5,Math.PI/2,0),...seq(36,u=>[22.5,33-u*63])];
    line(boards,"#6986a0",7);line(boards.map(([x,z])=>[x,z,.9]),"#9bb0c0",5);
    line(arc(0,net,2.9,Math.PI,2*Math.PI),"#ef9da7",2,"#cce9fa");
    cross(net,"#ed919a",2);
    const posts=[[-half,net],[half,net],[half*.83,net+1.6],[-half*.83,net+1.6]];
    line([...posts,posts[0]],"#c35c6b",3,"#b8cedcaa");
    for(const side of [-1,1]) {
      const a=side*half;
      line([[a,net],[a,net,height],[a*.83,net+1.6,height*.79],[a*.83,net+1.6]],"#a5baca",2,"#e1edf2a1");
    }
    for(let i=-9;i<=9;i++) {
      const x=i*half/9;
      line([[x,net,height],[x*.83,net+1.6,height*.79],[x*.83,net+1.6]],"#abc2cf",1.8);
    }
    for(let i=1;i<=6;i++) line([[-half*.83,net+1.6,height*i/8],[half*.83,net+1.6,height*i/8]],"#abc2cf",1.5);
    line([[-half,net],[-half,net,height],[half,net,height],[half,net]],"#cd3344",view==="eyes"?4:5);
  }
  const point=(row,i)=>row.slice(i,i+3);
  function person(q,j,project) {
    const who=6+11*j;
    const [x,,z,fx,fz]=q.slice(who,who+5);
    const keeper=j===2;
    const shade=colors[j?1-team:team];
    const stick=project(...point(q,who+5)), blade=project(...point(q,who+8));
    const foot=project(x,0,z);
    if (foot && !(j===0 && view==="eyes")) {
      const r=foot[2], size=view==="zone"?Math.max(13,r*.49):r*.41;
      if (view==="eyes") {
        const at=(u,y,f=0)=>project(x+u*fz+fx*f,y,z-u*fx+fz*f);
        disk(c,foot,size*1.35,"#183e591f",null,0,size*.33);
        const bend=keeper ? .74:1.02;
        for(const side of [-1,1]) {
          const mid=at(side*.18,bend*.55,.18);
          const end=at(side*(keeper ? .46:.31),.08,-.14);
          path(c,[at(side*.10,bend),mid,end],"#1b3348",r*.19);
          path(c,[mid,end],keeper?"#f5f7fa":shade,r*(keeper ? .29:.15));
          path(c,[at(side*.29,bend+.31),at(side*.46,bend-.02,.17)],shade,r*.18);
        }
        path(c,[at(0,bend-.12),at(0,bend+.33,.08)],shade,r*(keeper ? .84:.63));
        path(c,[at(-.26,bend+.05,.08),at(.26,bend+.05,.08)],"#e0f0f9",r*.053);
        disk(c,at(0,bend+.66,.16),r*.19,"#142d46","#f3fbff",Math.max(1,r*.026));
      } else {
        disk(c,foot,size+5,"#1746691c");
        if (keeper) {
          const rail=[-1,1].map(d=>project(x+d*.68*fz,0,z-d*.68*fx));
          path(c,rail,"#173e5b",size*1.17);path(c,rail,"#e3f1fb",size*.91);
        }
        disk(c,foot,size,shade,"#fff",Math.max(2,size*.09));
        const aim=project(x+.68*fx,0,z+.68*fz);
        if (aim) {
          const a=Math.atan2(aim[1]-foot[1],aim[0]-foot[0]);
          c.save();c.translate(foot[0],foot[1]);c.rotate(a);
          path(c,[[size*.86,-size*.32],[size*1.35,0],[size*.86,size*.32]],"#fff",2.4,"#fff");c.restore();
        }
        label(c,foot[0],foot[1],[linkTrials?"L":flow?"F":"D",linkTrials?"O":"G","GK"][j],Math.round(size*(keeper ? .76:1)),"#fff");
      }
    }
    if (stick && blade) {
      const stroke=Math.min(12,Math.max(4,blade[2]*.044));
      const guide=[stick,blade];
      if (view!=="eyes" && foot && j!==2) {
        const grip=[stick[0]*.87+blade[0]*.13,stick[1]*.87+blade[1]*.13];
        const armStart=[foot[0]*.68+grip[0]*.32,foot[1]*.68+grip[1]*.32];
        path(c,[armStart,grip],shade,stroke*1.28);
      }
      if (view==="eyes" && j) {
        const shoulder=project(x,.98,z);
        if (shoulder) {
          path(c,[shoulder,stick],shade,Math.max(3,shoulder[2]*.14));
          disk(c,stick,Math.min(32,Math.max(4,shoulder[2]*.091)),"#10283c");
        }
      }
      path(c,guide,"#ffffffd4",stroke+4);path(c,guide,j?"#7e4052":"#123550",stroke);
      if (view==="eyes" && j===0) {
        // A fixed hand side keeps the sleeve from flipping on a cross-body carry.
        const edge = -play.hand;
        const grip = point(q,who+5), end=point(q,who+8);
        const onStick=t=>project(...grip.map((v,k)=>v+t*(end[k]-v)));
        const near=onStick(.10);
        if (near) {
          const sleeve=[near[0]+edge*115,Math.max(h+22,near[1]+86)];
          const taper=(u,wid)=>[sleeve[0]*(1-u)+near[0]*u+edge*wid,sleeve[1]*(1-u)+near[1]*u];
          path(c,[taper(0,-44),taper(0,44),taper(1,23),taper(1,-23)],"#102338",5,colors[team]);
          path(c,[taper(.72,-24),taper(.72,24)],"#f7fbff",9);
          disk(c,near,27,"#183347","#fff",4,21);
          path(c,[onStick(.17),onStick(.21)],"#41bfba",stroke+2);
          path(c,[onStick(.225),onStick(.25)],"#299b9a",stroke+1);
        }
      }
      const high=q[who+9]>.18;
      disk(c,blade,stroke+2,high?"#fff":"#58e6c8",j?shade:"#007666",3.5);
    }
  }
  function traces(t,project) {
    if (!trail) return;
    for(const [offset,col] of [[14,"#009c87"],[0,"#ed8a3a"]]) {
      let prev=null;
      const span=offset===14?24:48;
      for(let i=Math.max(0,t-span);i<=t;i++){
        const q=play.track[i];
        const pos=(view==="hands"?makeLens(q):project)(...point(q,offset));
        c.globalAlpha=.72*(1-(t-i)/span);
        if (prev && pos) path(c,[prev,pos],col,view==="zone" ? 4:6);
        prev=pos;
      }
      c.globalAlpha=1;
    }
  }
  function target() {
    const r=play.shot;
    const scale=129, px=x=>304+x*scale, py=y=>276-y*scale, a=px(-half), b=px(half), top=py(height);
    goal.clearRect(0,0,608,334);
    goal.fillStyle="#11293f";goal.fillRect(a,top,b-a,276-top);
    for(let i=1;i<=2;i++){
      const x=a+(b-a)*i/3;
      path(goal,[[x,top],[x,276]],"#3c5b76",2);
      const y=top+(276-top)*i/3;
      path(goal,[[a,y],[b,y]],"#3c5b76",2);
    }
    path(goal,[[a-35,276],[b+35,276]],"#a4c1d4",4);
    path(goal,[[a,276],[a,top],[b,top],[b,276]],"#ff666c",9);
    if (linkTrials && play.bar!=null && r && r.xy) {
      const trail=play.track.slice(play.bar-first, r.end-first+1).map(p=>[px(sign*p[0]),py(p[1])]);
      path(goal,trail,"#fff",4);
      disk(goal,trail[0],11,"#ffae60","#071e2f",4);
    }
    if (r && r.xy) {
      const p=[px(sign*r.xy[0]),py(r.xy[1])];
      const color=scored(r) ? "#66e4cd" : "#ffae60";
      disk(goal,p,17,color,"#071e2f",6);disk(goal,p,6,"#132839");
    } else label(goal,304,178,r?"No projection":"No shot recorded",24,"#cbe2f3");
    label(goal,304,311,r ? scored(r) ? "GOAL LINE" : "PROJECTED AT NET" : "SHOT MAP",20,"#bfd7e7");
  }
  function render(t) {
    frame=t;const q=play.track[t], project=makeLens(q);
    const stamp=first+t;
    const shot=play.shot;
    $("phase").textContent = (shot && stamp>=shot.end) ? opts[active][2] :
      stamp<play.swing ? "Approach" : shot && stamp>=shot.tick ? "Released" : stamp<=play.swing+43 ? "Swing" : "Recovery";
    if (linkTrials && stamp===play.bar) $("phase").textContent="Crossbar";
    $("time").textContent = ((stamp+1)/100).toFixed(2)+" s";
    $("power").textContent = fmt(Math.hypot(q[3],q[5]));
    $("gap").textContent = Math.hypot(q[14]-q[0],q[15]-q[1],q[16]-q[2]).toFixed(2)+" m";
    $("bar").value=String(t);
    $("bar").setAttribute("aria-valuetext", ((stamp+1)/100).toFixed(2)+" seconds");
    rink(project);traces(t,project);
    for(const j of [2,1,0]) person(q,j,project);
    const puck=project(...point(q,0)), shadow=project(q[0],0,q[2]);
    if (puck) {
      const radius=Math.max(7,Math.min(28,puck[2]*.094));
      disk(c,shadow,radius*1.27,"#13273745",null,0,radius*.65);
      disk(c,puck,radius+3,"#f89539","#fff",3.4);
      disk(c,puck,radius*.68,"#122333");
      if (puck[0]<8 || puck[0]>w-8 || puck[1]<8 || puck[1]>h-8) {
        disk(c,[Math.max(10,Math.min(w-10,puck[0])),Math.max(10,Math.min(h-10,puck[1]))],10,"#ed8a3a","#111d2d",2.5);
      }
    }
    if(view==="eyes" && (!puck || puck[0]<0 || puck[0]>w || puck[1]<0 || puck[1]>h)) {
      label(c,w*.5,h-35,"Puck outside view",23,"#17354a");
    }
  }
  function link(){
    if (linkTrials && active!==0) url.searchParams.delete("moment");
    url.searchParams.set("shot",String(active+1));
    url.searchParams.set("view",view);
    try {history.replaceState(null,"",url);} catch {}
  }
  function choose(i) {
    active=i;
    const [k,name]=opts[i];
    play=plays[k]; first=play.first;last=play.track.length-1;
    team=play.shift%2;
    sign=team?1:-1;
    $("stage").className="stage "+(team?"red":"blue");
    $("name").textContent=play.start+" · "+name;
    if(routes){
      $("team").textContent=name.split(" · ")[0];
      $("compare").textContent=i===0?"See the save from here":"See the goal from here";
      $("compare").setAttribute("aria-label",i===0?"Switch to the saved shot at this moment":"Switch to the goal at this moment");
      $("compare").hidden=i>1;
    }
    $("bar").max=String(last);
    $("onset").style.left=(100*(play.swing-first)/last)+"%";
    $("match").href=(flow?"flow-"+play.style+".html":"games.html")+"?shift="+play.shift+"&time="+Math.max(0,first/100);
    const shot=play.shot;
    if(linkTrials){
      $("impact").hidden=play.bar==null;
      $("match").href="link-duel.html?leg="+play.shift+"&second="+(first/100).toFixed(2)+"&view=forward";
    }
    $("speed").textContent=shot ? fmt(shot.speed) : "—";
    $("verdict").textContent=linkTrials && play.bar!=null
      ? "Crossbar at 1.51 m. Goal 60 ms later at 1.13 m. Release depth 4.19 m."
      : lines(shot);
    $("delay").textContent=shot ? (10*(shot.tick+1-play.swing))+" ms" : "—";
    buttons.forEach((b,n)=>b.setAttribute("aria-pressed",String(n===i)));
    target();link();now=0;wait=0;previous=0;render(0);
  }
  function tick(t) {
    const step=previous?Math.min(100,t-previous):0;
    previous=t;
    now+=step*.1*Number($("rate").value);
    const k=Math.min(last,Math.floor(now));
    if(k!==frame)render(k);
    if(k===last) {
      if(!$("loop").checked){pause();return;}
      wait+=step;
      if(wait>=1050) {now=0;wait=0;}
    }
    raf=requestAnimationFrame(tick);
  }
  function pause(){
    cancelAnimationFrame(raf);raf=0;$("go").textContent="Play";
  }
  function toggle(){
    if(raf){pause();return;}
    if (frame===last) now=0;
    previous=0;wait=0;$("go").textContent="Pause";raf=requestAnimationFrame(tick);
  }
  function seek(t) {
    pause();now=Math.max(0,Math.min(last,t));wait=0;render(now);
  }
  function angle(name) {
    view=name;
    if(linkTrials) $("lookLabel").hidden=view!=="eyes";
    cameras.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===view)));
    render(frame);link();
  }
  for(const b of cameras) b.onclick=()=>angle(b.dataset.view);
  if (linkTrials) $("impact").onclick=()=>{ if(play.bar!=null)seek(play.bar-first); };
  if (routes) $("compare").onclick=()=>{
    const offset=frame+first-play.swing;
    choose(1-active);
    seek(play.swing-first+offset);
  };
  $("go").onclick=toggle;
  $("next").onclick=()=>seek(frame+1);
  $("back").onclick=()=>seek(frame-1);
  $("bar").oninput=()=>seek(Number($("bar").value));
  $("load").onclick=()=>seek(play.swing-first);
  if(linkTrials) $("look").onchange=()=>render(frame);
  $("trails").onchange=()=>{trail=$("trails").checked;render(frame);};
  document.addEventListener("keydown",e=>{
    if (e.target.matches("input,button,a,select")||e.metaKey||e.ctrlKey||e.altKey)return;
    if (e.code==="Space")toggle();
    else if(e.key==="ArrowLeft")seek(frame-1);
    else if(e.key==="ArrowRight")seek(frame+1);
    else return;
    e.preventDefault();
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
  const query=Number(url.searchParams.get("shot"));
  $("loading").hidden=true;$("stage").hidden=false;
  choose(query>=1&&query<=opts.length&&Number.isInteger(query)?query-1:0);angle(view);
  if (linkTrials && url.searchParams.get("moment")==="bar" && play.bar!=null) seek(play.bar-first);
  else if(!matchMedia("(prefers-reduced-motion: reduce)").matches)toggle();
  else seek(play.swing-first);
})();
