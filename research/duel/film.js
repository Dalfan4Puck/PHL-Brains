"use strict";

const $=x=>document.getElementById(x);
const pack=JSON.parse($('payload').textContent);
const review=pack.studies ? studyPage(pack.studies) : null;
const D=review ? review.item.doc : pack;
document.title=D.headline+" · PHL";
$('title').textContent=D.headline;
$('deck').textContent=D.title;
$('desc').textContent=D.description;

const cards=[0,1].map(i=>{
 const el=document.createElement("div");el.className="sheet";
 el.innerHTML='<div class="row"><div><h2></h2><p class="sub"></p></div><span class="tag"></span></div><canvas width="1024" height="570"></canvas><div class="numbers">'+["Skater speed","Toward puck","Body to puck","Puck speed","Blade height","Blade gap"].map(l=>'<div class="n">'+l+'<strong></strong></div>').join("")+'</div>';
 const fields=el.querySelectorAll('.n');
 fields[1].title="The skater’s speed along the line to the puck. Negative means moving away. A faster puck can still get away.";
 fields[2].title="Horizontal distance from the body centre to the puck.";
 fields[5].title="Three-dimensional distance from the centre of the working blade to the puck.";
 $('grid').appendChild(el);return {el,c:el.querySelector('canvas').getContext('2d'),nums:el.querySelectorAll('strong'),tag:el.querySelector('.tag')};
});
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
let index=0,at=0,view="hands",playing=false,previous=0,wait=0,from=-1,to=1;
const W=1024,H=570;
function camera(q,clip){
 const x=q[7],z=q[9],fx=q[10],fz=q[11],sgn=clip.slots[0]<5?1:-1;
 const n=Math.hypot(fx,fz)||1;
 const a=fx/n,b=fz/n;
 if(view==="ice"){
    const scale=H/31;
    return (X,Y,Z)=>[W*.5+(X-x)*sgn*scale,H*.59-((Z-z)*sgn+Y*.45)*scale,scale];
 }
 if(view==='height'){
    const k=clamp(304/Math.max(1.6,Math.hypot(q[0]-q[15],q[2]-q[17])),48,182);
    return (X,Y,Z)=>[304+((X-q[0])*b-(Z-q[2])*a)*k,285-((X-q[0])*a+(Z-q[2])*b)*k,k];
 }
 if(view==="hands"){
    const scale=H/6.95;
    return (X,Y,Z)=>[W*.5+((X-x)*b-(Z-z)*a)*scale,H*.765-((X-x)*a+(Z-z)*b+Y*.23)*scale,scale];
 }
 const v=.428, l=Math.sqrt(1-v*v),h=1.64;
 return (X,Y,Z)=>{
    const u=(X-x)*b-(Z-z)*a, d=(X-x)*a+(Z-z)*b+.17;
    const depth=l*d+v*(h-Y), y=v*d-l*(h-Y);
    if(depth<.11)return null;
    const scale=401/depth;
    return [W/2+u*scale,H*.475-y*scale,scale]
 };
}
// Both physical heights and the horizontal gap are measured at the
// displayed instant. Traces stop at that instant. The dots are sensor
// locations, not a proxy collision detector.
function heightPlot(c,clip,i,q) {
 const blade=16,flat=Math.hypot(q[0]-q[15],q[2]-q[17]);
 const left=641,right=991,top=160,bottom=365;
 const first=Math.max(0,i-Math.round(.4*clip.rate));
 const track=clip.track;
 const m=clip.heightRange||1.6;
 const Y=v=>bottom-clamp(v/m,0,1)*(bottom-top);
 const X=t=>right+(t-i)*(right-left)/(.4*clip.rate);
 const cm=v=>Math.round(v*100)+' cm';
 c.save();
 c.fillStyle='#fbfdff';c.fillRect(612,0,412,H-63);
 c.fillStyle='#d6e3ed';c.fillRect(611,0,2,H-63);
 function label(t,x,y,sz,col='#1a3349',alignment='left'){
   c.font='600 '+sz+'px system-ui';c.fillStyle=col;c.textAlign=alignment;c.fillText(t,x,y);
 }
 const teal='#007968',black='#102a40';
 label('HEIGHT OVER ICE',left,48,21);
 label('Blade  '+cm(q[blade]),left,103,25,teal);
 label('Puck  '+cm(q[1]),right,103,25,black,'right');
 for(let j=0;j<=4;j++){
   c.fillStyle='#d7e4ee';c.fillRect(left,Y(m*j/4),right-left,j===0?3:1);
 }
 label(cm(m),left,149,19,'#50697f');
 label('Ice',right,bottom+27,20,'#50697f','right');
 label('−400 ms',left,bottom+27,20,'#50697f');
 for(const [s,color] of [[1,black],[blade,teal]]){
   c.strokeStyle=color;c.beginPath();
   for(let t=first;t<=i;t++){
     const y=Y(track[t][s]/1000);
     if(t===first)c.moveTo(X(t),y);else c.lineTo(X(t),y);
   }
   c.lineWidth=s===blade?5:4;c.stroke();
   c.fillStyle=color;c.beginPath();c.arc(right,Y(q[s]),8,0,2*Math.PI);c.fill();
 }
 label('From above',left,451,23);
 label(cm(flat),right,451,26,black,'right');
 label('Blade centre to puck centre',left,486,19,'#50697f');
 c.restore();
}
function draw(card,clip){
 const i=clamp(Math.round(clip.offset+at*clip.rate),0,clip.track.length-1),q=clip.track[i].map(x=>x/1000),c=card.c,P=camera(q,clip);
 const pulse=clip.hits[i];
 const caption=pulse?(pulse===2?'Backhand':pulse===3?'Forehand':'Contact'):clip.hold[i]?'Control':'Loose';
 card.odds?.(i);
 const sweep=clip.spans.some(([a,b])=>i>=a&&i<=b);
 card.tag.textContent=clip.contacts[i]===3?'Both sticks':pulse>=2?caption:sweep?'Full sweep':clip.opp[i]?'Rival control':caption;
 card.tag.title=(sweep?'Full sweep · ':'')+caption;
 const panel=card.el.querySelector('.thought'),state=panel.querySelector('span'),status=panel.querySelector('.mode');
 status.className='mode';status.title='';state.title='';
 const seen=clip.observations?.[i];
 const readLabel=panel.querySelector('b');
 readLabel.textContent=clip.log&&seen!==undefined?(seen<0?'Opening read':'Read at '+(seen/100).toFixed(2)+' s'):'Read';
 readLabel.title='Last completed frame before this command. Some opponent information arrives later.';
 if(at*clip.rate>clip.track.length-.01){
    card.tag.textContent=clip.goal?'Goal':'End';state.textContent='Play stopped';status.textContent='Last frame';
 }else if(clip.log){
    const [neutral,own,opp,press,rush,cover,mix,me,them,pursuit=0,reach=0,tweak=0,stance=0,rank=0,chosen=0,confidence=0,step=0,changed=0,out=0,quality=0,during=0,altered=0,grip=0,lift=0,age=0,activeGrip=0,gesture=0,edge=0,part=0,changedHand=0,route=0,lead=0,beat=0,turned=0,duel=0,merit=0,phase=0,acted=0,exit=0,safeGain=0,cycle=0,escaped=0,lower=0,diff=0,stepLow=0,alteredLow=0,sweepX=0,pitchAssist=0,yawAssist=0,follow=0,turnKey=0,turnConfidence=0,turnAge=0,turnChange=0,returnRisk=0,gapChange=0,readEarly=0,pressureStep=0,rawPlan=0,pathGain=0,pathTick=0,moved=0,lateral=0,drive=0,wrist=0,inputChanged=0,consult=0,opinionGap=0,choiceRead=0,usingRead=0,looked=0,shotHope=0,releaseAge=0,shotChanged=0,waitChoice=0,waitGain=0,thinking=0,delayed=0,slowAxes=0,arrival=0,oldReach=0,heldBack=0,inMotion=0,aimPitch=0,aimYaw=0,adjusted=0]=clip.log[i], ps=[neutral,own,opp], best=Math.max(...ps);
    const planKey=visiblePlan(rawPlan,own,pathTick,moved);
    const kind=ps.indexOf(best);
    state.textContent=['Loose','Ours','Rival’s'][kind]+' '+best+'%';
    state.title='Before the current action. Loose '+neutral+'%, ours '+own+'%, opponent '+opp+'%. Predicted touch within 150 ms, ours '+me+'%, opponent '+them+'%.';
    const late=rush>=15&&mix>0&&!press;
    const play=['','Sprint turn','Sprint','Sprint turn','Ctrl turn','Ctrl slide','Ctrl turn','Brake'][(out||chosen)/100];
    const settle=activeGrip&&['','Sprint cut','Sprint cut','Pivot','Pivot','Wrist turn','Wrist turn','Roll','Roll','Cut and reach','Cut and reach','Pitch','Pitch'][grip/100];
    const touchName=['','Quiet blade','Short sweep','Short sweep','Wide sweep','Wide sweep','Pitch','Pitch','Roll','Roll','Rolled sweep','Rolled sweep','Diagonal','Diagonal','Diagonal','Diagonal'][Math.abs(gesture)/100];
    const routeName=['','Sprint cut','Sprint','Sprint cut','Skate turn','Skate','Skate turn','Ctrl turn','Ctrl slide','Ctrl turn','Backwards turn','Backwards','Backwards turn','Brake'][route/100];
    const moveName=['','Quick reach','Quick reach','Carve','Carve','Reach and carve','Reach and carve'][Math.abs(duel)/100];
    const safetyName=['','Brake','Pivot','Pivot','Reverse','Reverse','Carve','Carve','Sweep','Sweep','Stop and sweep','Stop and sweep','Reverse and sweep','Reverse and sweep'][exit/100];
    const decision=(value,used)=>'Estimated advantage '+(value/100).toFixed(2)+(used?' · changed input':' · ordinary input');
    const degree=[0,24,27,30,33,36,40][lower/100];
    const response=planKey===-4100?{
      name:pathTick<=50?'Check grip':'Delay turn · '+pathGain+'%',different:true,
      title:'Evasive turn deferred. On the last read the estimated chance of ownership was '+pathTick+'% and the chance of losing a hold in 0.3 s was '+pathGain+'%.'
    }:planKey===-4000?{
      name:moved?'Next touch · '+pathGain+'%':'Loss risk '+pathGain+'%',different:!!moved,
      title:'Chance of losing the current hold in the next 0.3 s if carrying. Estimated control now '+pathTick+'%.'
    }:inMotion?{
      name:'PHL approach',different:!!adjusted,
      title:'The skater is moving the blade toward an estimated pitch of '+(aimPitch/100).toFixed(1)+'° and yaw of '+(aimYaw/100).toFixed(1)+'°. The roll is separate.'
    }:slowAxes?quietReach(slowAxes,arrival,oldReach,heldBack):planKey<=-2100?wristTurn(planKey,pathTick,moved):planKey<=-1100?{
      name:(['','Draw away','Cup left','Cup right','Across left','Across right','Absorb'][-planKey/100-10]||'Pull')+' · '+pathTick/100+'/6',
      different:!!moved,
      title:'The skater anticipates a second stick. Directions are relative to the blade hand.'
    }:planKey<0?{
      name:(['','Meet','Through','Forehand path','Backhand path','Pull','Out'][-planKey/100]||'Check')+' · '+pathTick/100+'/6',
      different:!!moved,
      title:'Intended path of the checking blade. The contact badge uses the actual face of the stick.'
    }:delayed||thinking?{
      name:'Hold · '+(thinking/100),different:!!delayed,
      title:'Keeping the usual stick and reconsidering a fresh swing. Estimated advantage '+(waitGain/100).toFixed(2)
    }:looked||releaseAge?{
      name:releaseAge?'Swing · '+(releaseAge/100)+'/14':'Hold',different:!!shotChanged,
      title:'Shot predictor at decision '+shotHope+'%. '+(shotChanged?'Wrist adjusted.':'Usual wrist.')+' This describes the choice. See the tape for the outcome.'
    }:consult||usingRead?{
      name:usingRead?'Second read':'First read',different:!!usingRead,
      title:'Current possession estimates differ by '+opinionGap+' percentage points. '+(consult?'New comparison.':'Continuing with the second reader.')
    }:sparring(lateral,drive,wrist,inputChanged);
    status.title=response?response.title:planKey?'PHL path · expected advantage '+(pathGain/100).toFixed(2)+(moved?' · adjusted':' · unchanged'):readEarly?'Rival control next 0.18 s · '+returnRisk+'% · gap change in 0.10 s '+gapChange+' cm':turnKey?'Steering · '+(turnAge/100)+' decisions · estimate '+(turnConfidence/100).toFixed(2)+(turnChange?' · changed':' · already moving this way'):follow?'PHL path at 0.13 s, lateral '+sweepX+' cm in stick coordinates · adjustment '+(pitchAssist/100).toFixed(1)+'° pitch, '+(yawAssist/100).toFixed(1)+'° yaw':lower?decision(diff,alteredLow):exit?decision(safeGain,escaped):duel?decision(merit,acted):route?'Expected route advantage '+(lead/100).toFixed(2)+(turned?' · changed feet':' · same feet'):gesture?'Expected advantage '+(edge/100).toFixed(2)+(changedHand?' · changed wrist':' · same wrist'):settle?'Expected recovery advantage '+(lift/100).toFixed(2):play?('Expected advantage '+((out?quality:confidence)/100).toFixed(2)+((out?altered:changed)?' · changed skating input':' · same skating input')):'';
    status.textContent=response?response.name:planKey?'Path '+(planKey/100)+' · '+(pathTick/100)+'/4':readEarly?(pressureStep?'Step in · ':'Alert · ')+returnRisk+'%':turnKey?(turnKey>0?'Escape · ':'Check · ')+Math.abs(turnKey/100):follow?'PHL wrist · '+(yawAssist/100).toFixed(1)+'°':lower?'Pitch · '+degree+'° '+stepLow/100+'/5':exit?'Net · '+safetyName+' '+cycle/100+'/8':duel?(duel>0?'Shield · ':'Strip · ')+moveName+' '+phase/100+'/6':gesture?(gesture>0?'Carry · ':'Check · ')+touchName+' '+part/100+'/2':settle?'Recover · '+settle+' '+(age/100)+'/5':play?(out?'Carry · ':'Check · ')+play+' '+((out?during:step)/100)+'/8':route?'Cut off · '+routeName+' '+beat/100+'/5':rank>0?'Shielding touch':rank<0?'Challenging stick':stance>=15?'Ready stance '+stance+'%':tweak>0?'Guarding puck':tweak<0?'Poke adjustment':reach?'Late sweep '+reach+'%':pursuit?'Backchecking':cover?'Protecting':press?'Pressing':late?'Last reach':mix?'Positioning stick':'Original control';
    status.className+=' '+(response?(response.different?'on':''):follow?'on':lower?'press':exit?'late':duel>0?'on':duel<0?'press':gesture>0?'on':gesture<0?'late':out||cover||tweak>0||rank>0?'on':late||reach||tweak<0||rank<0?'late':press||pursuit||route?'press':'');
 }else{
    state.textContent='No possession estimate';status.textContent='Original control';
 }
 card.tag.className="tag "+(pulse?'touch':clip.hold[i]?'good':'');
 const sky=c.createLinearGradient(0,0,0,H);
 sky.addColorStop(0,view==='eyes'?'#d7e5f0':'#edf5fa');sky.addColorStop(.62,'#f7fcff');sky.addColorStop(1,'#e6f1f8');
 c.fillStyle=sky;c.fillRect(0,0,W,H);c.lineCap='round';c.lineJoin='round';
 function disk(p,r,color,edge,width=2,ratio=1) {
   if(!p||!isFinite(r)||r<=0)return;
   c.beginPath();c.ellipse(p[0],p[1],r,r*ratio,0,0,2*Math.PI);c.fillStyle=color;c.fill();
   if(edge){c.lineWidth=width;c.strokeStyle=edge;c.stroke()}
 }
 function path(points,color,width=1,fill=null) {
   c.beginPath();let start=true;
   for(const p of points){if(!p){start=true;continue}if(start)c.moveTo(...p.slice(0,2));else c.lineTo(...p.slice(0,2));start=false}
   if(fill){c.fillStyle=fill;c.fill()}c.lineWidth=width;c.strokeStyle=color;c.stroke();
 }
 const seq=(n,f)=>Array.from({length:n+1},(_,j)=>f(j/n));
 const arc=(x,z,r,a=0,b=2*Math.PI,y=0)=>seq(48,u=>P(x+r*Math.cos(a+(b-a)*u),y,z+r*Math.sin(a+(b-a)*u)));
 const cross=(z,color,width)=>path(seq(80,u=>P(45*u-22.5,0,z)),color,width);
 for(let t=-22;t<23;t+=2) path(seq(64,u=>P(t,0,u*93-46.5)),'#dce9f1',1.4);
 for(let z=-46;z<47;z+=2)cross(z,'#dce9f1',1.25);
 cross(0,"#e4a4b3",4);
 const boundary=y=>[...seq(56,u=>P(-22.5,y,u*66-33)),...arc(-9,33,13.5,Math.PI,Math.PI/2,y),...seq(16,u=>P(u*18-9,y,46.5)),...arc(9,33,13.5,Math.PI/2,0,y),...seq(56,u=>P(22.5,y,33-u*66)),...arc(9,-33,13.5,0,-Math.PI/2,y),...seq(16,u=>P(9-u*18,y,-46.5)),...arc(-9,-33,13.5,-Math.PI/2,-Math.PI,y)];
 path(boundary(0),'#637e94',6);path(boundary(1),'#839cb1',4);
 for(const s of [-1,1]){
   const z=D.net*s,h=D.height,m=D.half;
   cross(z,'#eeaabb',3);cross(s*15,'#91beda',5);
   for(const x of [-10,10])path(arc(x,31*s,6),'#efbac0',2);
   path(arc(0,z,2.9,0,-s*Math.PI),'#e0a2ac',3,'#addcf580');
   const back=z+s*1.58;
   path([P(-m,0,z),P(-m*.85,0,back),P(m*.85,0,back),P(m,0,z)],'#a6b8c5',3,'#e8eef4cc');
   for(let l=-9;l<=9;l++)path([P(l*m/9,h,z),P(l*m*.85/9,h*.78,back),P(l*m*.85/9,0,back)],'#bbc9d4',1.3);
   for(let l=1;l<=6;l++)path([P(-m*.85,h*l/8,back),P(m*.85,h*l/8,back)],'#bbc9d4',1.3);
   path([P(-m,0,z),P(-m,h,z),P(m,h,z),P(m,0,z)],'#cf3450',view==='eyes'?5:4);
 }
 const J=(j,r=0)=>7+j*14+r,pt=(a,j)=>P(a[j],a[j+1],a[j+2]);
 const trail=(k,color)=>path(clip.track.slice(Math.max(0,i-Math.round(clip.rate*.245)),i+1).map(row=>P(row[k]/1000,row[k+1]/1000,row[k+2]/1000)),color,view==='ice'?4:6);
 trail(0,'#64748b80');trail(J(0,8),'#36a79780');
 function man(j){
   const k=J(j), [x,,z,fx,fz]=q.slice(k,k+5), keeper=clip.role[j]===3;
   const same=(clip.slots[j]<5)===(clip.slots[0]<5);
   const color=clip.slots[j]<5?(j===0?'#b91c34':'#cf3f57'):(j===0?'#155baf':'#4888c4');
   const foot=P(x,0,z),stick=pt(q,k+5),blade=pt(q,k+8);
   if(foot && !(j===0&&view==='eyes')){
     let r=foot[2];const radius=Math.max(10,.37*r);
     if(view==='eyes'){
       const a=(u,y,v=0)=>P(x+u*fz+v*fx,y,z-u*fx+v*fz);
       disk(foot,r*.5,'#21456320',null,0,.24);
       const end=keeper ? .75:.98;
       for(const side of [-1,1]){
          path([a(.1*side,end),a(.23*side,.5,.2),a(side*(keeper ? .54:.30),.09,-.12)],'#21374e',.2*r);
          path([a(.23*side,.5,.2),a(side*(keeper ? .54:.30),.09,-.12)],keeper?'#fafafa':color,(keeper ? .32:.17)*r);
          path([a(.24*side,end+.35),a(.43*side,end,.13)],color,.2*r);
       }
       path([a(0,end-.09),a(0,end+.29,.07)],color,r*(keeper ? .73:.56));
       path([a(-.23,end+.16,.05),a(.23,end+.16,.05)],'#eef7ff',r*.04);
       disk(a(0,end+.69,.15),.18*r,'#27384a','#e3ecf7',Math.max(1,r*.023));
     }else{
       if(j===0)disk(foot,radius+7,color+'23',color,2);
       if(keeper)path([P(x-.65*fz,0,z+.65*fx),P(x+.65*fz,0,z-.65*fx)],color,radius*1.2);
       disk(foot,radius,color,'#fff',2.5);
       path([foot,P(x+.42*fx,0,z+.42*fz)],'white',Math.max(3,radius*.12));
     }
   }
   if(blade){
      const thick=clamp(.057*blade[2],3,14);
      const ink=j===0?'#007968':'#34495a';
      path([stick||[W*.5,H+30],blade],ink,thick);
      const toe=P(q[k+8]+q[k+11],q[k+9]+q[k+12],q[k+10]+q[k+13]);
      path([blade,toe],ink,thick*1.8);
      disk(blade,clamp(.09*blade[2],4,18),q[k+9]>.18?'#fff':ink,ink,Math.max(2,thick*.47));
   }
 }
 clip.slots.map((n,j)=>j).sort((a,b)=>Math.hypot(q[J(b)]-q[7],q[J(b,2)]-q[9])-Math.hypot(q[J(a)]-q[7],q[J(a,2)]-q[9])).forEach(man);
 const puck=pt(q,0);
 if(puck){
   const size=clamp(puck[2]*.103,6,26);
   disk(P(q[0],0,q[2]),size*1.2,'#2135483b',null,0,.6);
   if(pulse)disk(puck,size+9,'#f29a2440','#ef8d19',4);
   disk(puck,size,'#101b27','white',2);
 }
 if(view==='height')heightPlot(c,clip,i,q);
 function badge(x,y,txt,w=null,fill='#15324cec'){
   c.font='600 20px system-ui';const width=w||c.measureText(txt).width+26;
   c.fillStyle=fill;c.beginPath();c.roundRect(x,y,width,35,6);c.fill();
   c.fillStyle='#fff';c.textAlign='center';c.fillText(txt,x+width/2,y+24)
 }
 badge(19,18,clip.rate+' Hz   ·   '+clip.source+'   ·   '+(i+clip.frame-clip.offset));
 if(at<(-clip.offset)/clip.rate-.001||at>(clip.track.length-1-clip.offset)/clip.rate+.0099)badge(view==='height'?438:W-171,18,'Play stopped',151);
 if(Number.isInteger(selection?.room)&&view!=='height')roomMark(clip,i,P,disk,path,c,badge);
 if(Number.isInteger(clip.relief)&&view!=='height')reliefMark(clip,i,P,path,c,badge);
 if(clip.forecast&&view!=='height')forecastMark(clip,i,P,disk,path,c,badge);
 if(clip.ctrl){
   const [u,v,s,p,b,r]=clip.ctrl[i];let x=19;
   const [pitch,yaw]=clip.aim[i];badge(638,H-52,'Pitch '+(pitch/100).toFixed(1)+'°    Yaw '+(yaw/100).toFixed(1)+'°',352,'#15324cd9');
   for(const [label,enabled,w] of [['W',v>0,42],['A',u<0,42],['S',v<0,42],['D',u>0,42],['Sprint',s,88],['Pivot',p,78],['Brake',b,78],['Roll '+r,r,95]]){
     badge(x,H-52,label,w,enabled?'#164e90':'#6b829995');x+=w+6
   }
 }
 const gap=Math.hypot(q[0]-q[J(0,8)],q[1]-q[J(0,9)],q[2]-q[J(0,10)]);
 const pursuit=pursuitMeter(clip.track[i],clip.track[i-1]);
 const projected=pursuit.toward===null?'–':(Math.round(pursuit.toward*10)/10).toFixed(1)+' m/s';
 const values=[q[6].toFixed(1)+' m/s',projected,pursuit.distance.toFixed(1)+' m',
    Math.hypot(q[3],q[5]).toFixed(1)+' m/s',Math.round(q[J(0,9)]*100)+' cm',gap.toFixed(2)+' m'];
 values.forEach((v,j)=>card.nums[j].textContent=v)
}
function releases(card,video,show,clip) {
 const line=card.el.querySelector('.release');
 line.replaceChildren();
 const stamp=tick=>(tick/100).toFixed(2)+' s';
 function go(tick,text,hint,good=false){
   const b=document.createElement('button');
   b.type='button';b.className=good?'on':'';
   b.textContent=text;b.title=hint+' · '+stamp(tick);
   b.setAttribute('aria-label',text+' at '+stamp(tick));
   b.onclick=()=>{start(false);move(tick/100)};
   return b;
 }
 function item(side,first,second,text){
   const d=document.createElement('div');
   const badge=document.createElement('b');
   badge.textContent=side?'Blue':'Red';badge.className=side?'blue':'red';
   const info=document.createElement('span');info.textContent=text;
   d.append(badge);if(first)d.append(first);
   d.append(info);if(second)d.append(second);
   line.append(d);
 }
 if(Number.isInteger(clip.relief)){
   const t=clip.relief;
   const row=document.createElement('div');
   for(const [add,name] of [[0,'Challenge'],[29,'30 ticks'],[99,'1 s']]){
      const tick=t+add;if(tick>=clip.track.length)continue;
      const how=['Challenge','Touch','Backhand','Forehand','Contact'][clip.hits[tick]]||name;
      row.append(go(tick,(add?name:how)+' · '+stamp(tick),'Interval includes the first tick'));
   }
   line.append(row);
 }
 if(selection?.marks){
   const actions=document.createElement('div');
   for(const tick of selection.marks){
     if(!Number.isInteger(tick)||tick<0||tick>=video.track.length)continue;
     const names=[0,1].flatMap(side=>{
       const hit=video.rows[side].hits[tick];
       if(!hit)return [];
       const label=['','touch','backhand','forehand','touch'][hit]||'touch';
       return [(side?'Blue ':'Red ')+label];
     });
     const label=names.length>1?'Both sticks':names[0]||'View';
     actions.append(go(tick,label+' '+stamp(tick),names.join(' and ')||'Same tick in both plays'));
   }
   if(actions.childElementCount)line.append(actions);
 }
 if(!show||!video.shots)return;
 // Film stores the compact reads (source columns 103 and 108 become 72 and 77).
 // Use the recorded interval lengths. Some commands cover 3 ticks and others 4.
 const firstSwing=[null,null];
 for(const side of [0,1]){
   const reads=video.rows[side].read;
   if(!reads?.length||reads[0].length<74)continue;
   const swing=reads.findIndex(r=>r[72]===100);
   const wait=reads.findIndex(r=>r[77]===100);
   if(swing<0&&wait<0)continue;
   const slice=i=>video.lengths.slice(0,i).reduce((a,b)=>a+b,0);
   if(swing>=0)firstSwing[side]=slice(swing);
   const held=wait>=0&&(swing<0||wait<swing);
   const first=held?go(slice(wait),'Wait '+stamp(slice(wait)),'Keep handling and look again'):null;
   const second=swing<0?null:go(slice(swing),'Swing '+stamp(slice(swing)),'First input of a shot motion');
   item(side,first,second,held?(swing<0?'No later swing':'Recheck'):'First chance');
   line.lastChild.className='shotStart';
   const startAt=slice(held?wait:swing);
   const rival=video.rows[1-side];
   const hit=rival.hits.findIndex((v,i)=>v&&i>=startAt&&i<startAt+100);
   if(hit>=0){
      const how=rival.hits[hit]===2?'Backhand':rival.hits[hit]===3?'Forehand':'Stick contact';
      const when=swing>=0&&hit<slice(swing)?' · before swing':'';
      item(1-side,go(hit,'Touch '+stamp(hit),'First opposing stick contact in the next second'),null,how+when);
   }
 }
 let net=false;
 for(const s of video.shots){
   const names={goal:'Goal',keeper:'Keeper touch',blocked:'Blocked',plane:'On target',iron:'Post',wide:'Miss',timeout:'End of play'};
   const name=names[s.result]||'End of shot';
   const speed=s.speed.toFixed(2)+' m/s';
   const depth=s.depth.toFixed(2)+' m from goal line';
   const swing=firstSwing[Number(s.actor===5)];
   const early=swing!==null&&s.tick<swing;
   const how=(s.corner?' · corner':s.placed?' · placed':'')+(early?' · before swing':'');
   const hint=s.result==='keeper'&&s.onTarget?'On target by projection at the last clear frame':name+how;
   const lift=go(s.tick,'Shot '+stamp(s.tick),speed+' · '+depth);
   item(s.actor===5,lift,go(s.end,name+' '+stamp(s.end),hint,s.result==='goal'),speed+how);
   if(s.result==='goal')net=true;
 }
 if(video.goal&&!net)item(video.goal<0,null,go(video.track.length-1,'Goal '+stamp(video.track.length-1),'Last sample of the scoring interval',true),'No credited scoring shot');
 if(!video.shots.length&&!video.goal){
   const note=document.createElement('span');
   note.textContent='No separated shot';line.append(note);
 }
}
function move(time){
 if(!clips.length||pending)return;
 at=clamp(time,from,to);
 $('seek').value=at.toString();$('time').textContent=(at>0?'+':'')+at.toFixed(2)+' s';
 active().forEach((clip,i)=>{draw(cards[i],clip);cards[i].second?.(at);cards[i].cursor.style.left=100*at/(to+.01)+'%'});
}
function start(v){
 if(v&&(pending||!clips.length))return;
 playing=v;$('toggle').textContent=v?'Pause':'Play';previous=0;wait=0;
 if(v&&at>=to-.001)move(from);
}
function strip(row,values,color) {
 let k=0;
 while(k<values.length){
   if(!values[k]){k++;continue;}
   let x=k;
   while(k<values.length&&values[k]===values[x])k++;
   const bar=document.createElement('span');bar.className='block '+color[values[x]];
   bar.style.left=x/(to+.01)+'%';bar.style.width=(k-x)/(to+.01)+'%';
   bar.title=(x/100).toFixed(2)+' to '+(k/100).toFixed(2)+' s';row.append(bar);
 }
}
function timeline(card,c) {
 const lanes=card.el.querySelector('.mini');lanes.replaceChildren();
 const moved=c.hold.map((v,i)=>c.spans.some(([a,b])=>i>=a&&i<=b)?1:0);
 for(const [values,colors] of [
     [c.hold.map((v,i)=>v?1:c.opp[i]?2:0),['','own','rival']],
     [c.contacts.map(v=>v===2?0:v),['','solo','','duel']],
     [moved,['','verified']]]){
   const row=document.createElement('div');row.className='track';strip(row,values,colors);lanes.append(row);
 }
 card.cursor=document.createElement('span');card.cursor.className='cursor';lanes.append(card.cursor);
 lanes.onclick=e=>{const r=lanes.getBoundingClientRect();start(false);move((to+.01)*(e.clientX-r.left)/r.width)};
}
// Each shift is an independent gzip member. Only decompress the visible pair.
const choices = [[0,1,'Defending']];
if(D.names.length>=3) choices.push([1,2,'Protecting the puck']);
if(D.names.length>=4) choices.push([0,3,'Both skills'],[2,3,'After the turnover']);
const roleName = {defending:'defender',attacking:'carrier'};
const kindName = {practice:'Practice',studio:'Wrist practice',facing:'Head-on',trailing:'Chasing',close:'Close pressure','constructed chase':'Practice chase'};
const cache = new Map();
if(D.pairs?.length) choices.splice(0,choices.length,...D.pairs);
let clips=[],visible=[],pos=0,version=0,pending=false,startAt=0,selection=null;
const active=()=>clips;
const jump=()=>startAt;
async function tape(i,k) {
 const id='track-'+(review?review.index+'-':'')+i+'-'+k;
 if(cache.has(id))return cache.get(id);
 const bytes=Uint8Array.from(atob($(id).textContent),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 const movie=JSON.parse(await new Response(stream).text());
 for(let j=1;j<movie.track.length;j++){
   const v=movie.track[j],u=movie.track[j-1];
   for(let c=0;c<v.length;c++)v[c]+=u[c];
 }
 if(cache.size>7)cache.delete(cache.keys().next().value);
 cache.set(id,movie);
 return movie;
}
function perspective(entry,k,movie,side){
 const team=movie.rows[side];
 const seats=side===0?[0,1,2,3]:[2,3,0,1];
 const track=movie.track.map(row=>[...row.slice(0,6),row[6+side],
   ...seats.flatMap(j=>row.slice(8+14*j,22+14*j))]);
 const repeated=values=>values.flatMap((v,i)=>Array(movie.lengths[i]).fill(v));
 const ctrl=repeated(team.cmd);
 let end=-1;
 const observations=movie.lengths.flatMap(n=>{const start=end;end+=n;return Array(n).fill(start);});
 return {...team,observations,rate:100,track,source:entry.title,goal:movie.goal,
   forecast:entry.forecast?repeated(entry.forecast[side]):null,model:k,
   slots:seats.map(n=>[0,4,5,9][n]),role:seats.map(n=>[1,3,1,3][n]),frame:0,offset:0,
   log:team.read?repeated(team.read):null,ctrl,aim:ctrl.map(v=>v.slice(6,8)),name:D.names[k].split('|')[side===entry.carrier?0:1]||D.names[k].split('|')[0],opponent:D.names[k].split('|')[side===entry.carrier?1:0]||D.names[k].split('|')[0]};
}
function category(player) {
 const name={none:'No 0.5 s hold',takeaway:'Direct steal',pickup:'First possession',delayed:'Delayed recovery',other:'Other recovery'};
 return name[player.origin];
}
function focusEvent(q) {
 const f=$('filter').value;
 if(f==='urgent')return q.breaks.find(v=>v.beaten&&v.separated)?.tick;
 if(f==='strip'||f==='takeaway')return q.breaks.find(v=>v.held)?.tick;
 if(f==='moves')return q.spans[0]?.[0];
 if(f==='escape')return q.escapes[0];
 if(f==='delayed')return q.priorLoss;
 return q.breaks.find(v=>v.held)?.tick??q.breaks[0]?.tick??q.long??(q.first<1200?q.first:50);
}
function rows(){
 if(D.cross)return fourRows();
 const which=$('filter').value;
 if(which==='reel'){
   return D.highlights.map((s,n)=>({...s,n:D.panels.findIndex(p=>p.key===s.key)}));
 }
 const [a,b]=choices[Number($('series').value)];
 const role=$('role').value;
 return D.panels.map((p,n)=>{
   const l=p.data[a][role],r=p.data[b][role];
   const ok={all:true,takeaway:r.origin==='takeaway',delayed:r.origin==='delayed',
     strip:r.strip,urgent:r.urgent,moves:r.moves,gain:r.hold&&!l.hold,loss:l.hold&&!r.hold,fail:!r.hold,
     trailing:p.kind==='trailing',escape:r.escape,shot:l.shots||r.shots,goal:l.gf||l.ga||r.gf||r.ga};
   if(!ok[which])return null;
   const title=p.title+'   ·   '+kindName[p.kind]+'   /   '+category(r);
   const pick=which==='loss'?l:r;
   const when=focusEvent(pick);
   return {n,key:p.key,title,role,series:Number($('series').value),jump:Math.max(0,(when??50)/100-.48)};
 }).filter(Boolean);
}
function describe(l,r,role) {
 const mid=role==='defending'?'The first half-second recovery':'The first half-second hold';
 const label=m=>m.long===null?'none':(m.long/100).toFixed(2)+' s';
 const lead=mid+' starts at '+label(l)+' on the left and '+label(r)+' on the right.';
 function more(m){
   const clean=m.breaks.find(b=>b.held);
   if(clean)return 'The right skater wins a direct takeaway at '+(clean.tick/100).toFixed(2)+' s.';
   if(m.origin==='delayed')return 'On the right the opponent had already lost control before the recovery.';
   if(m.escape)return 'On the right the skater leaves pressure while moving with control.';
   if(m.direct)return 'On the right the puck comes off the opponent’s stick without a clean takeaway.';
   return 'No direct takeaway on the right.';
 }
 const summary=l.long===null&&r.long===null?'Neither skater holds for half a second in the opening five seconds or before the whistle.':
   l.long===null||r.long===null?(l.long===null?'Only the right':'Only the left')+' skater gets the half-second hold.':lead;
 return summary+' '+more(r);
}
function list(key,run=false) {
 visible=rows();
 const el=$('moment');
 el.replaceChildren();
 visible.forEach((s,i)=>el.add(new Option((i+1)+'   '+s.title,i)));
 if(!visible.length){
   el.add(new Option('No matches in this filter',''));
   version++;pending=false;
   $('note').textContent='No matching plays. Choose another filter.';
   $('counter').textContent='0 / 0';$('now').textContent='No plays';
   $('grid').style.visibility='hidden';
   start(false);clips=[];
   return;
 }
 choose(Math.max(0,visible.findIndex(p=>p.key===key)),run);
}
async function choose(n,run=false,keepTime=false) {
 if(!visible.length)return;
 if(D.cross)visible=fourRows();
 const ticket=++version;
 const moment=at;
 pos=(n+visible.length)%visible.length;
 selection=visible[pos];index=selection.n;
 const section=D.panels[index],role=selection.role;
 for(const k of ['room','roomAfter'])if($(k))$(k).hidden=!Number.isInteger(selection.room);
 const [a,b]=D.studio?strokeOptions(section):D.replies?replyTable(section,role):choices[selection.series];
 const seat=section.carrier^(role==='defending'?1:0);
 start(false);pending=true;
 $('series').value=selection.series;
 $('role').value=role;
 $('moment').value=pos;
 if(review) review.show(selection.series);
 if(D.cross)showFour(selection,section);
 $('grid').classList.add('busy');
 $('note').textContent='Preparing the two recordings…';
 try{
   const videos=D.dual?[await tape(index,0)]:await Promise.all([tape(index,a),tape(index,b)]);
   if(D.dual)videos.push(videos[0]);
   if(version!==ticket)return;
   clips=videos.map((v,i)=>{
     const side=D.dual?seat^i:seat;
     const clip=perspective(section,[a,b][i],v,side);
     if(side!==section.carrier&&Number.isInteger(selection?.relief?.[i]))clip.relief=selection.relief[i];
     if(D.dual)differentEyes(clip,section,side,v,cards[i]);
     return clip;
   });
   // Keep both charts on a single vertical scale for the whole play.
   let peak=1000;
   for(const v of clips)for(const sample of v.track)peak=Math.max(peak,sample[16],sample[1]);
   for(const v of clips)v.heightRange=Math.ceil(peak/250)*.25;
   from=0;to=(Math.max(...clips.map(c=>c.track.length))-1)/100;
   const stats=[section.data[a][role],section.data[b][D.dual?'attacking':role]];
   const plural=(v,name)=>v+' '+name+(v===1?'':'s');
   clips.forEach((c,i)=>{
     const card=cards[i],s=stats[i];
     const line=[(c.control/100).toFixed(2)+' s control',plural(c.moves,'move'),plural(c.pokes,'poke')];
     card.el.querySelector('h2').textContent=c.name+(clips[0].name===clips[1].name?' vs '+c.opponent:'');
     card.el.querySelector('.sub').textContent=line.join('   ·   ');
     card.el.querySelector('.sub').title='Skating outside sustained pushes '+(s.skating/100).toFixed(2)+' s, pushing '+(s.pushing/100).toFixed(2)+' s.';
     timeline(card,c);
     releases(card,videos[i],videos.some(v=>v.shots?.length||v.goal||
        [0,1].some(j=>v.rows[j].read?.some(r=>r[72]===100||r[77]===100))),c);
     clocks(card,videos[i],section,[a,b][i],selection.jump||0,role,selection.room);
     if(section.recoveries)breakoutClock(card,section.recoveries[[a,b][i]][role]);
   });
   startAt=clamp(selection.jump||0,0,to);
   $('seek').min=0;$('seek').max=to;$('seek').step=.01;
   $('tick').style.left=((D.studio?section.at/100:startAt)*100/to)+'%';
   $('now').textContent=section.title+'   ·   '+(seat?'Blue':'Red')+' '+roleName[role]+'   ·   '+kindName[section.kind];
   $('counter').textContent=(pos+1)+' / '+visible.length;
   $('note').textContent=D.cross?fourNote(selection,section):selection.note||describe(stats[0],stats[1],role);
   cards.forEach(({el})=>{delete el.querySelector('h2').dataset.policy});
   blind(true);
   $('grid').style.visibility='visible';
   pending=false;
   move(keepTime?moment:startAt);
   start(run);
 }catch(error){
   if(ticket===version){
    $('grid').style.visibility='hidden';
    $('note').textContent='Unable to load the recording. Open the complete file in a current Chromium or Firefox browser. '+String(error);
    clips=[];pending=false;
   }
   console.error(error);
 }finally{
   if(ticket===version)$('grid').classList.remove('busy');
 }
}
function blind(reshuffle){
 const on=$('blind').checked;
 if(on&&reshuffle)cards[0].el.dataset.swap=Math.random()<.5?'1':'0';
 const swap=on&&cards[0].el.dataset.swap==='1';
 document.body.classList.toggle('blind',on);
 cards.forEach(({el},i)=>{
   el.style.order=String(swap?1-i:i);
   if(on){
     el.querySelector('h2').dataset.policy=el.querySelector('h2').textContent;
     el.querySelector('h2').textContent='Skater '+((swap?1-i:i)?'B':'A');
   }else if(el.querySelector('h2').dataset.policy){
     el.querySelector('h2').textContent=el.querySelector('h2').dataset.policy;
     delete el.querySelector('h2').dataset.policy;
   }
 });
 $('reveal').hidden=!on;
 if(on)$('revealText').textContent='Compare pursuit, stick control and the next touch before revealing the two players.';
 else if(reshuffle)$('revealText').textContent='';
}
function initialize(u) {
 $('blind').checked=u.searchParams.get('blind')==='1';
 $('blind').onchange=()=>{if(!$('blind').checked)$('reveal').click();else blind(true)};
 $('reveal').onclick=()=>{
    start(false);
    const flipped=cards[0].el.dataset.swap==='1';
    const name=i=>cards[i].el.querySelector('h2').dataset.policy;
    $('revealText').textContent='A was '+name(+flipped)+'. B was '+name(+!flipped)+'. '+(flipped?'Panels are now back in their original order.':'Panel order is unchanged.');
    $('blind').checked=false;
    blind(false);
 };
 for(const c of cards){
   const lanes=document.createElement('div');lanes.className='mini';
   const eye=document.createElement('div');eye.className='thought';
   eye.innerHTML='<b>Read</b><span></span><div class="mode"></div>';
   const firing=document.createElement('div');firing.className='release';
   c.el.querySelector('canvas').after(eye,firing);
   const controls=document.createElement('div');controls.className='clocks';
   c.el.append(lanes,controls);
 }
 choices.forEach(([a,b,name],i)=>$('series').add(new Option(name,i)));
 $('filter').querySelector('[value="reel"]').disabled=!D.highlights.length;
 $('filter').value=D.highlights.length?'reel':'all';
 if(u.searchParams.has('key')||u.searchParams.has('series'))$('filter').value='all';
 if(u.searchParams.has('series'))$('series').value=clamp(parseInt(u.searchParams.get('series'))||0,0,choices.length-1);
 if(u.searchParams.get('role')==='attacking')$('role').value='attacking';
 const shift=clamp((parseInt(u.searchParams.get('play'))||review?.item.pick||1)-1,0,D.highlights.length-1);
 $('prev').onclick=()=>choose(pos-1,playing);
 $('next').onclick=()=>choose(pos+1,playing);
 $('filter').onchange=()=>list(null,playing);
 for(const k of ['series','role'])$(k).onchange=()=>{
   if($('filter').value==='reel')$('filter').value='all';
   const oldKey=selection?.key;
   if(k==='series')$('role').value=$('series').value==='1'?'attacking':'defending';
   list(oldKey,playing);
 };
 if(D.cross)fourSetup(u);
 if(D.dual){bothSeats();$('filter').value='reel'}
 if(D.studio)strokeSetup();
 if(D.highlights.some(h=>Number.isInteger(h.room)))roomButtons();
 $('loop').checked=!D.studio&&D.highlights.length>0;
 list(u.searchParams.get('key')||D.highlights[shift]?.key,u.searchParams.get('pause')!=='1');
}
function update(t){
 if(playing&&!document.hidden){
    const dt=previous?Math.min(150,t-previous):0;previous=t;
    if(at>=to){wait+=dt;if(wait>=720){wait=0;if($('loop').checked&&visible.length>1)choose(pos+1,true);else move(from)}}
    else move(at+dt*.001*Number($('speed').value));
 }
 requestAnimationFrame(update)
}
function setView(mode){
 view=mode;
 document.querySelectorAll('[data-view]').forEach(b=>{
    const active=b.dataset.view===view;b.classList.toggle('active',active);
    b.setAttribute('aria-pressed',active?'true':'false');
 });
 move(at)
}
$('seek').oninput=e=>{start(false);move(Number(e.target.value))};
$('toggle').onclick=()=>start(!playing);
$('zero').onclick=()=>{start(false);move(jump())};$('begin').onclick=()=>{start(false);move(0)};
$('moment').onchange=e=>choose(Number(e.target.value),playing);
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
document.addEventListener("keydown",e=>{
 if(e.target.matches("select,input")||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.code==="Space"&&!e.target.matches("button")){start(!playing);e.preventDefault()}
 if(e.code==="ArrowLeft"||e.code==="ArrowRight"){start(false);move(at+(e.code==="ArrowLeft"?-1:1)*(e.shiftKey ? .1:.01));e.preventDefault()}
});
const u=new URL(location.href);
initialize(u);
setView(['eyes','hands','ice','height'].includes(u.searchParams.get('view'))?u.searchParams.get('view'):(D.view||'hands'));
requestAnimationFrame(update);
