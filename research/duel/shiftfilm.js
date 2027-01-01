"use strict";
const $ = id => document.getElementById(id);
const D = JSON.parse($('payload').textContent);
const c = $('ice').getContext('2d'), W = c.canvas.width, H = c.canvas.height;
const names = ['Red','Blue'], ink = '#10243a', colour = ['#d43651','#0873d6'];
const clamp = (a,b,c) => Math.min(c,Math.max(b,a));
const when = t => (t / 100).toFixed(2), fmt = t => when(t).padStart(5,'0');
const human = {trailing:'Chase',facing:'Head-on',close:'Close battle'};
const row = ['rr','bb'].map(id => [...$(id).children].slice(1));
let movie = null, index = 0, tick = 0, pos = 0, generation = 0, recent = -2, ready = false;
let playing = false, previous = 0, frame = 0;
let cam = 'follow';
function line(ctx,a,b,width,stroke) {
 ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
 ctx.lineWidth=width;ctx.strokeStyle=stroke;ctx.stroke();
}
function dot(ctx,p,r,fill,stroke,w=1) {
 ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);
 ctx.fillStyle=fill;ctx.fill();
 if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=w;ctx.stroke()}
}
function textAt(ctx,t,x,y,size,fill) {
 ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle=fill;
 ctx.font='bold '+size+'px system-ui,sans-serif';ctx.fillText(t,x,y);
}
// Draw the sheet once. Coordinates on the canvas are +z right and +x down.
function sheet() {
 const tile = document.createElement('canvas'), scale=42;
 tile.width=96*scale;tile.height=48*scale;
 const d=tile.getContext('2d');
 d.translate(tile.width/2,tile.height/2);d.scale(scale,scale);
 const edge='#879eb3', red='#d88e98', blue='#80b7dc';
 d.beginPath();d.roundRect(-46.5,-22.5,93,45,13.5);
 d.fillStyle='#fbfdff';d.fill();d.lineWidth=.38;d.strokeStyle=edge;d.stroke();
 d.save();d.clip();
 for (const i of [-1,1]) {
    const z=i*D.net;
    line(d,[i*12.5,-25],[i*12.5,25],.31,blue);
    dot(d,[z,0],2.8,'#cfedf9',red,.10);
    d.fillStyle='#fbfdff';d.fillRect(z,-3,i*3.2,6);
    line(d,[z,-25],[z,25],.12,red);
    for(const j of [-1,1]){
       dot(d,[i*30,j*10],6.4,'transparent',red,.10);
       dot(d,[i*30,j*10],.36,red);
       dot(d,[i*10,j*10],.32,red);
       for(const u of [-1,1])for(const v of [-1,1]){
         line(d,[i*30+u*.65,j*10+v*.5],[i*30+u*1.9,j*10+v*.5],.08,red);
         line(d,[i*30+u*.65,j*10+v*.5],[i*30+u*.65,j*10+v*1.6],.08,red);
       }
    }
    d.fillStyle='#d8e0e7';
    d.fillRect(z,-D.half,i*1.46,2*D.half);
    for(let x=-D.half;x<D.half;x+=.24)line(d,[z,x],[z+i*1.46,x],.035,'#7d9bad');
    for(let x=.2;x<1.46;x+=.24)line(d,[z+i*x,-D.half],[z+i*x,D.half],.035,'#7d9bad');
    for(let x of [-D.half,D.half])line(d,[z,x],[z+i*1.46,x],.14,'#b94650');
    line(d,[z+i*1.46,-D.half],[z+i*1.46,D.half],.14,'#b94650');
    for(let x of [-D.half,D.half])dot(d,[z,x],.14,'#b94650');
 }
 line(d,[0,-25],[0,25],.22,red);
 dot(d,[0,0],6.4,'transparent',blue,.13);dot(d,[0,0],.4,blue);
 d.restore();return tile;
}
const rink=sheet();
function trackFocus(m){
 // Smooth the viewing camera only. No player or puck positions get smoothed.
 const centres=m.track.map(q=>{
   let x=q[0], z=q[2], n=1, far=0;
   for(const j of [8,36]){
      const gap=Math.hypot(q[j]-q[0],q[j+2]-q[2]);
      const w=.55*clamp((17-gap)/8,0,1);
      far=Math.max(far,Math.min(gap,18));
      x+=q[j]*w;z+=q[j+2]*w;n+=w;
   }
   return [x/n,z/n,far];
 });
 for(const dir of [1,-1]){
   for(let i=dir>0?1:centres.length-2;i>=0&&i<centres.length;i+=dir){
     for(let j=0;j<3;j++){
       const k=j===2?.025:.11;
       centres[i][j]=k*centres[i][j]+(1-k)*centres[i-dir][j];
     }
   }
 }
 return centres;
}
function camera(q){
 let x=0,z=0,scale=15.7,angle=0,height=.31;
 if(cam==='follow'){
    const [cx,cz,far]=movie.focus[tick];
    scale=H/clamp(12+far*.8,16,27);
    x=clamp(cx,-23.9+H/scale/2,23.9-H/scale/2);
    z=clamp(cz,-48+W/scale/2,48-W/scale/2);
 }else if(cam==='hands'){
    x=q[0];z=q[2];scale=H/7.5;height=.1;
 }else if(cam!=='full'){
    const b=cam==='red'?8:36;
    angle=-Math.PI/2-Math.atan2(q[b+3],q[b+4]);
    scale=H/14.4;x=q[b]+q[b+3]*3.6;z=q[b+2]+q[b+4]*3.6;height=.32;
 }
 const sn=Math.sin(angle),co=Math.cos(angle);
 const project=(X,Y,Z)=>[W/2+((Z-z)*co-(X-x)*sn)*scale,H/2+((X-x)*co+(Z-z)*sn-height*Y)*scale];
 return {x,z,scale,angle,project};
}
function draw(){
 if(!ready)return;
 const q=movie.track[tick],{x,z,scale:s,angle,project:P}=camera(q);
 const wide=cam==='full', dark='#122639', owner=actual(tick);
 c.fillStyle='#dfebf1';c.fillRect(0,0,W,H);
 c.save();c.translate(W/2,H/2);c.rotate(angle);c.scale(s,s);
 c.drawImage(rink,-z-48,-x-24,96,48);c.restore();
 c.lineJoin=c.lineCap='round';
 const points=(v,j)=>P(v[j],v[j+1],v[j+2]);
 const size=clamp(s*.51,14,52),stick=clamp(s*.061,3,7);
 const trails=(j,n,w,col)=>{
    c.save();
    for(let f=Math.max(0,tick-n);f<tick;f+=2){
       c.globalAlpha=.06+.45*(1-(tick-f)/n);
       line(c,points(movie.track[f],j),points(movie.track[Math.min(tick,f+2)],j),w,col);
    }
    c.restore()
 };
 if(cam!=='hands'){
   for(const i of [0,1])trails(8+i*28,60,size*.28,colour[i]);
 }
 trails(0,32,clamp(.08*s,3,8),'#df8c0c');
 for(const i of [0,1,2,3]){
    const j=8+14*i,team=i>>1,goalie=i%2===1,col=colour[team];
    const centre=points(q,j),root=points(q,j+5),blade=points(q,j+8);
    const vx=q[j+3],vz=q[j+4];
    const point=(X,Z)=>P(q[j]+(vx*Z+vz*X)*size/s,q[j+1],q[j+2]+(vz*Z-vx*X)*size/s);
    const end=sign=>P(q[j+8]+sign*q[j+11],q[j+9]+sign*q[j+12],q[j+10]+sign*q[j+13]);
    if(cam==='hands')trails(j+8,16,4,col);
    if(!goalie&&owner===team)dot(c,centre,size*1.47,col+'15',col,size*.09);
    for(const dir of [-1,1]){
       if(goalie){
          line(c,point(dir*.29,.38),point(dir*.94,.26),size*1.05,ink);
          line(c,point(dir*.29,.38),point(dir*.94,.26),size*.84,'white');
       }else{
          line(c,point(dir*.54,-.74),point(dir*.59,.42),size*.31,dark);
       }
    }
    line(c,centre,root,size*.30,col);
    line(c,root,blade,stick+2,'white');line(c,root,blade,stick,dark);
    line(c,end(-1),end(1),stick*2.3,dark);line(c,end(-1),end(1),stick*1.26,col);
    const touching=!goalie && movie.rows[team].hits[tick];
    if(touching)dot(c,blade,Math.max(9,.38*s),'#ffd26466',col,3);
    dot(c,centre,size,col,'white',Math.max(2,size*.1));
    c.fillStyle=col;c.beginPath();
    for (const p of [point(-.38,.89),point(0,1.44),point(.38,.89)])c.lineTo(...p);
    c.closePath();c.fill();
    textAt(c,goalie?'G':team?'B':'R',centre[0],centre[1],size*1.17,'#fff');
 }
 const puck=points(q,0),r=clamp(s*.124,7,15);
 if(q[1]>.22)dot(c,P(q[0],0,q[2]),r*.9,'#15283c4a');
 dot(c,puck,r+3,'#f9b838','#fff',2);dot(c,puck,r,ink);
 const tag=(str,X,Y,col)=>{
    c.font='bold 21px system-ui';const b=c.measureText(str).width/2+13;
    X=clamp(X,b+10,W-b-10);Y=clamp(Y,32,H-32);
    c.fillStyle=col;c.beginPath();c.roundRect(X-b,Y-19,b*2,38,8);c.fill();textAt(c,str,X,Y,21,'#fff')
 };
 if(puck[0]<0||puck[1]<0||puck[0]>W||puck[1]>H){
    const dx=puck[0]-W/2,dy=puck[1]-H/2,b=Math.max(Math.abs(dx)/W,Math.abs(dy)/H)*2;
    tag('PUCK',W/2+dx/b,H/2+dy/b,ink);
 }
 if(!wide){
    const k=Math.max(2,Math.round(155/s)),x0=30,y0=H-37;
    line(c,[x0,y0],[x0+s*k,y0],4,'#597488');
    for(const X of [x0,x0+s*k])line(c,[X,y0-6],[X,y0+6],4,'#597488');
    textAt(c,k+' m',x0+s*k/2,y0-21,21,'#486277');
 }
 if(tick===movie.track.length-1 && movie.goal)tag((movie.goal>0?'RED':'BLUE')+' GOAL',W/2,66,ink);
}
function actual(t) {
 return movie.rows[0].hold[t]?0:movie.rows[1].hold[t]?1:-1;
}
function show(t){
 if(!ready)return;
 tick=clamp(Math.floor(t),0,movie.track.length-1);
 const q=movie.track[tick], own=actual(tick);
 $('seek').value=tick;
 $('time').textContent=fmt(tick)+' / '+fmt(movie.track.length)+' s';
 const seen=movie.seen[movie.steps[tick]];
 $('seen').textContent=seen<0?'Opening read':'Read '+(seen/100).toFixed(2)+' s';
 $('owner').textContent=own<0?'Loose puck':names[own]+' controls';
 $('owner').style.color=own<0?ink:colour[own];
 $('pSpeed').textContent='Puck '+Math.hypot(...q.slice(3,6)).toFixed(1)+' m/s';
 for(const s of [0,1]){
    const v=movie.rows[s],j=16+28*s;
    const a=Math.hypot(q[0]-q[j],q[1]-q[j+1],q[2]-q[j+2]);
    const b=v.read[movie.steps[tick]].slice(0,3);
    const best=Math.max(...b);
    const team=[-1,s,1-s][b.indexOf(best)];
    row[s][0].textContent=q[6+s].toFixed(1)+' m/s';
    row[s][1].textContent=a<1?Math.round(a*100)+' cm':a.toFixed(1)+' m';
    row[s][2].textContent=['—','Stick','Back','Fore','Both'][v.hits[tick]];
    row[s][3].textContent=(team===-1?'Loose':names[team])+' '+best+'%';
    row[s][3].style.color=team<0?ink:colour[team];
 }
 const arr=D.games[index].events;
 let k=arr.length-1;while(k>=0 && arr[k].t>tick)k--;
 if(k>=0&&tick-arr[k].t>100)k=-1;
 if(recent!==k){
    const buttons=$('events').children;
    if(recent>=0)buttons[recent].removeAttribute('aria-current');
    if(k>=0){
       const list=$('events'),item=buttons[k];
       item.setAttribute('aria-current','true');
       if(playing&&!list.matches(':hover')&&!list.contains(document.activeElement)){
           const top=item.getBoundingClientRect().top-list.getBoundingClientRect().top;
           if(top<0||top+item.offsetHeight>list.clientHeight)list.scrollTop+=top-list.clientHeight*.32;
       }
    }
    recent=k;
 }
 draw();
}
function paint(game){
 const d=$('band').getContext('2d');
 d.canvas.width=game.length;
 for(let t=0;t<game.length;t++){
   d.fillStyle=colour[actual(t)]||'#c4d3de';d.fillRect(t,0,1,16);
 }
 const [a,b]=game.sides, empty=game.length-a.control-b.control, bins=[a.control,empty,b.control];
 for(let i=0;i<3;i++)$('bars').children[i].style.width=(bins[i]/game.length*100)+'%';
 $('rt').textContent=when(a.control)+' s';$('bt').textContent=when(b.control)+' s';
 $('loose').textContent=when(empty)+' s loose';
 $('source').textContent=game.source;
 $('stats').replaceChildren();
 for(const [label,item] of [['Player','name'],['Checks','checks'],['Sweeps','moves'],['Shots','shots'],['On target','targets']]){
    const p=document.createElement('div');p.className='label small';
    for(const [value,k]of [[a[item],'red'],[label,''],[b[item],'blue']]){
      const span=document.createElement(k?'b':'span');span.className=k;span.textContent=value;p.append(span);
    }
    $('stats').append(p);
 }
 const list=$('events');list.replaceChildren();list.scrollTop=0;
 for(const e of game.events){
    const btn=document.createElement('button');
    const time=document.createElement('time'),div=document.createElement('div'),b=document.createElement('b'),sub=document.createElement('span');
    time.textContent=fmt(e.t);b.className=e.s?'blue':'red';b.textContent=names[e.s]+' · '+e.name;
    sub.textContent=e.detail;div.append(b,sub);btn.append(time,div);
    btn.onclick=()=>{clearCue();move(e.t-80);play(true)};
    list.append(btn);
 }
 if(!game.events.length){
    const empty=document.createElement('p');empty.className='small';empty.textContent='No marked plays this shift.';list.append(empty);
 }
 $('count').textContent=game.events.length+' marked';
 $('caption').textContent=D.games.length+' of '+D.total+' shifts · '+D.leg+' · '+game.key+' · Same play continues after a turnover. A goal ends the shift.';
}
// Walk actual markers in schedule order, including the unsuccessful checks.
const categories = [
 ['recovery','Clean recoveries'],['behind','Checks from behind'],['return','Opponent gets it back'],
 ['clear','Clears from behind'],['exit','Skates clear'],['back','Backhand recoveries'],
 ['check','All direct checks'],['sweep','Full sweeps'],['shot','Shots'],['goal','Goals']
];
const chapters = D.games.flatMap((g,i)=>g.events.map(e=>({i,e})));
const plays = new Map();
let cue=-1;
$('skill').add(new Option('Find a play across all shifts…',''));
for(const [key,label] of categories){
 const matches=chapters.filter(m=>m.e.tags.includes(key));
 plays.set(key,matches);
 const opt=new Option(label+' · '+matches.length,key);
 opt.disabled=!matches.length;
 $('skill').add(opt);
}
function clearCue(){
 cue=-1;
 $('cue').hidden=true;
}
function findPlay(direction){
 const group=plays.get($('skill').value);
 if(!group||!group.length)return;
 cue=cue===-1?(direction>0?0:group.length-1):(cue+direction+group.length)%group.length;
 const {i,e}=group[cue];
 $('cue').hidden=false;
 $('cue').textContent=(cue+1)+' / '+group.length+'   ·   Shift '+(i+1)+' at '+fmt(e.t)+' s   ·   '+names[e.s]+' '+e.name.toLowerCase()+'   ·   '+e.detail;
 const at=Math.max(0,e.t-125);
 if(ready&&i===index){move(at);play(true)}
 else loadShift(i,true,at,true);
}
function pickSkill(){
 clearCue();
 const group=plays.get($('skill').value);
 $('earlier').disabled=$('jump').disabled=!group||!group.length;
 findPlay(1);
}
$('skill').onchange=pickSkill;
$('earlier').onclick=()=>findPlay(-1);
$('jump').onclick=()=>findPlay(1);
$('advance').onclick=()=>{
 const on=$('advance').getAttribute('aria-pressed')!=='true';
 $('advance').setAttribute('aria-pressed',String(on));
 $('advance').textContent='Auto-next '+(on?'on':'off');
};
pickSkill();
function step(now){
 if(!playing||!ready)return;
 if(previous)pos+=Math.min(250,now-previous)*Number($('speed').value)/10;
 previous=now;
 if(Math.floor(pos)!==tick)show(pos);
 if(pos>=movie.track.length){
   play(false);
   if($('advance').getAttribute('aria-pressed')==='true' && index+1<D.games.length)loadShift(index+1,true);
   return;
 }
 frame=requestAnimationFrame(step);
}
function play(on){
 cancelAnimationFrame(frame);
 playing=!!(on&&ready);previous=0;
 if(playing){
    if(tick===movie.track.length-1){pos=0;show(0)}
    frame=requestAnimationFrame(step);
 }
 $('play').textContent=playing?'Pause':ready&&tick===movie.track.length-1?'Replay':'Play';
}
function move(t){
 if(!ready)return;
 show(t);pos=tick;play(false);
}
async function loadShift(n,go=false,t=0,jumping=false){
 if(!jumping)clearCue();
 const run=++generation;
 play(false);ready=false;recent=-2;index=n;
 $('shift').value=String(n);
 $('prev').disabled=n===0;$('next').disabled=n===D.games.length-1;
 $('owner').textContent='Reading shift…';
 $('state').hidden=true;$('ice').style.opacity='.45';
 try{
   const bytes=Uint8Array.from(atob($('shift'+n).textContent),a=>a.charCodeAt(0));
   const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
   const m=await new Response(stream).json();
   if(run!==generation)return;
   for(let f=1;f<m.track.length;f++){
      const q=m.track[f],r=m.track[f-1];
      for(let i=0;i<q.length;i++)q[i]+=r[i];
   }
   for(const q of m.track)for(let i=0;i<q.length;i++)q[i]/=1000;
   m.steps=m.lengths.flatMap((k,i)=>Array(k).fill(i));
   let end=-1;
   m.seen=m.lengths.map(n=>{const start=end;end+=n;return start;});
   if(m.steps.length!==m.track.length||m.steps.length!==D.games[n].length)throw Error('Unaligned replay');
   m.focus=trackFocus(m);movie=m;
   $('seek').max=m.track.length-1;ready=true;
   paint(D.games[n]);move(t);play(go);
   $('ice').style.opacity='1';
 }catch(err){
   ready=false;$('state').textContent='The tape could not be opened. Use a current browser with gzip decompression. '+err.message;
   $('state').hidden=false;
 }
}
D.games.forEach((game,i)=>{
 const label=(i+1)+' / '+D.games.length+'   ·   '+(human[game.kind]||game.kind)+'   ·   '+(game.key.endsWith('red')?'Red':'Blue')+' starts';
 $('shift').add(new Option(label,i));
});
$('play').onclick=()=>play(!playing);
$('ice').onclick=()=>play(!playing);
$('seek').oninput=e=>move(Number(e.target.value));
$('back').onclick=()=>move(tick-1);$('fwd').onclick=()=>move(tick+1);
$('prev').onclick=()=>loadShift(index-1,playing);$('next').onclick=()=>loadShift(index+1,playing);
$('camera').onchange=e=>{cam=e.target.value;draw()};
$('shift').onchange=e=>loadShift(Number(e.target.value),playing);
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play(!playing)}
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();move(tick+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?100:1))
 }
});
const params=new URLSearchParams(location.search);
const start=D.games.findIndex(g=>g.key===params.get('game'));
const input=Number(params.get('t'));
if(['full','follow','red','blue','hands'].includes(params.get('cam')))cam=$('camera').value=params.get('cam');
loadShift(Math.max(0,start),!params.has('pause'),Number.isFinite(input)?Math.round(input*100):0);
