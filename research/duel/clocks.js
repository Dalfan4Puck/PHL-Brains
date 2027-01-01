// Loss and hold are different events. A single tick of regained control
// ends this search even if the next opposing hold comes shortly afterwards.
// Blue and Red always mean the colours on the ice, independent of the
// camera seat. All intervals are half-open, including a one-tick return.
function nextSecond(skater,t,lost,won){
 const len=Math.min(100,skater.opp.length-t);
 let ours=0,after=0,run=0,longest=0,back=null;
 const bands=[];
 for(let j=0;j<len;j++){
   const opponent=skater.opp[t+j];
   if(opponent&&back===null)back=j;
   const owner=opponent?lost:skater.hold[t+j]?won:'Loose';
   if(back===null&&owner===won){
     ours++;
     longest=Math.max(longest,++run);
   }else{
     run=0;
     if(owner===won)after++;
   }
   if(bands.length&&bands.at(-1).owner===owner)bands.at(-1).n++;
   else bands.push({owner,n:1});
 }
 const fmt=j=>(j/100).toFixed(2)+' s';
 let label=len<100?'Only '+fmt(len)+' on tape':back!==null?lost+' back after '+fmt(back):
   longest>=50?'Held 0.5 s, no return':ours>=50?'Split hold, no return':ours?'Brief control, no return':'Loose for 1 s';
 const stamp=back===null?won+' controlled '+fmt(ours):
   won+' '+fmt(ours)+' before + '+fmt(after)+' after';
 return {len,ours,after,total:ours+after,back,longest,bands,stamp,label};
}

function showSecond(card,review,a){
 const {bands,stamp,label,len,total,back}=a.second;
 const text=document.createElement('div'),line=document.createElement('div');
 const status=document.createElement('strong');
 status.textContent=label;
 text.append(status,'  ·  '+stamp);
 if(back!==null)text.append(' = '+(total/100).toFixed(2)+' s');
 line.className='secondLine';
 let cursor=0;
 for(const band of bands){
   const part=document.createElement('i');
   part.className='band'+band.owner;
   part.style.width=band.n+'%';
   part.title=band.owner+'  '+((a.t+cursor)/100).toFixed(2)+' to '+((a.t+cursor+band.n)/100).toFixed(2)+' s';
   cursor+=band.n;line.append(part);
 }
 const marker=document.createElement('i');marker.className='when';
 line.append(marker);
 card.second=t=>{
   const index=Math.round(t*100)-a.t;
   marker.hidden=index<0||index>=len;
   marker.style.left=clamp(index,0,100)+'%';
 };
 line.onclick=e=>{
   const r=line.getBoundingClientRect();
   start(false);
   move((a.t+clamp(Math.floor(100*(e.clientX-r.left)/r.width),0,len-1))/100);
 };
 const view=document.createElement('div');view.append(text,line);
 const links=document.createElement('nav');
 links.setAttribute('aria-label','Changes of possession');
 const jump=(word,tick,title)=>{
   const button=document.createElement('button');
   button.textContent=word+' '+(tick/100).toFixed(2);
   button.title=title+' at tick '+tick+(tick>=a.t+100?' · Beyond the first second':'');
   button.onclick=()=>{start(false);move(tick/100)};
   links.append(button);
 };
 if(a.regained===null)jump('End',a.t+len-1,'Last measured tick in this window');
 else jump(a.lost,a.regained,a.lost+' first recovers');
 if(a.reclaimed!==null)jump(a.won,a.reclaimed,a.won+' first wins it back again');
 review.replaceChildren(view,links);
}

function checkEvents(skater,meta,lost,won) {
 const rows=[],n=skater.opp.length;
 for(let t=1;t<n;t++){
   if(!skater.opp[t-1]||skater.opp[t])continue;
   const hit=meta.breaks.find(b=>b.tick===t);
   const check=!!(skater.contacts[t]&1);
   const regained=skater.opp.indexOf(1,t);
   const stop=regained<0?n:regained;
   let hold=null,grip=null,run=0,both=0;
   while(t+both<n&&skater.contacts[t+both]===3)both++;
   for(let k=t;k<stop;k++){
     if(grip===null&&skater.hold[k])grip=k;
     run=skater.hold[k]?run+1:0;
     if(run===50){hold=k-49;break}
   }
   // The published scorer, not the presence of a navigation target, decides credit.
   const takeaway=!!hit?.held;
   const credit=takeaway?'Takeaway':hit?'Disruption':check?'Brief contest':hold!==null?'Loose recovery':'Loss';
   const duration=k=>k+' tick'+(k===1?'':'s');
   const text=hold!==null?won+' first holds for 0.5 s at '+(hold/100).toFixed(2)+' s':
     regained>=0?lost+' back after '+duration(regained-t):'No settled hold before the end';
   const reclaim=regained<0?-1:skater.hold.indexOf(1,regained+1);
   rows.push({t,hold,grip,lost,won,both,regained:regained<0?null:regained,
     reclaimed:reclaim<0?null:reclaim,check,
     second:nextSecond(skater,t,lost,won),disruption:!!hit,takeaway,text:credit+' · '+text+(both?' · Both '+duration(both):'')});
 }
 return rows;
}

function clocks(card,video,entry,k,focus=0,role='defending',pressure=null) {
 const panel=card.el.querySelector('.clocks');
 const rows=[1-entry.carrier,entry.carrier].flatMap(side=>checkEvents(video.rows[side],
   entry.data[k][side===entry.carrier?'attacking':'defending'],
   side?'Red':'Blue',side?'Blue':'Red'));
 panel.replaceChildren();card.second=null;
 rows.sort((a,b)=>a.t-b.t);
 if(!rows.length){panel.textContent='No loss of control.';return}
 const pick=document.createElement('select');
 pick.setAttribute('aria-label','Loss of control');
 rows.forEach(({t,lost},i)=>pick.add(new Option(lost+' loses · '+(t/100).toFixed(2)+' s',i)));
 // Attacking camera follows the carrier losing it. Defending camera follows the same strip.
 const lost=entry.carrier?'Blue':'Red';
 const at=r=>r.t>=Math.round(focus*100);
 let upcoming=rows.findIndex(r=>r.t===entry.hit);
 if(upcoming<0)upcoming=rows.findIndex(r=>r.disruption&&r.lost===lost&&at(r));
 if(upcoming<0)upcoming=rows.findIndex(r=>r.lost===lost&&at(r));
 if(upcoming<0)upcoming=rows.findIndex(at);
 if(Number.isInteger(pressure)){
   const who=entry.carrier?'Blue':'Red';
   const here=video.rows[entry.carrier].hold;
   if(here[pressure]&&here.slice(pressure).every(Boolean)){
     panel.textContent=who+' keeps the puck from this check to the end of the shift.';
     return;
   }
   const next=rows.findIndex(r=>r.t>pressure&&r.lost===who);
   if(next>=0)upcoming=next;
 }
 if(upcoming>=0)pick.selectedIndex=upcoming;
 const review=document.createElement('div');
 review.className='second';
 const loss=document.createElement('button'),grip=document.createElement('button');
 const summary=document.createElement('span');
 grip.textContent='Start of hold';
 loss.title='Freeze at the selected loss of control';
 const row=()=>rows[pick.selectedIndex];
 const freeze=t=>{start(false);move(t/100)};
 loss.onclick=()=>freeze(row().t);
 grip.onclick=()=>{if(row().hold!==null)freeze(row().hold)};
 const show=()=>{
   const a=row();
   grip.disabled=a.hold===null;
   grip.title=grip.disabled?'No half-second hold before a return or the end':
     'Tick '+a.hold+' · Half a second confirmed at tick '+(a.hold+49);
   summary.textContent=a.text.replace(/ · (Red|Blue) back after \d+ ticks?/,'');
   showSecond(card,review,a);
   loss.textContent=pick.selectedIndex?'Loss':'First loss';
 };
 pick.onchange=()=>{show();loss.click()};
 panel.append(pick,loss,grip,summary,review);
 show();
}

// These codes show a requested option, including one already chosen by
// the ordinary player. Directions are relative to the skater's stick hand.
function sparring(lateral,drive,wrist,changed){
 const parts=[
  ['','Off side','Straight','Stick side'][lateral/100],
  ['','Sprint','Ctrl','Forward','Brake'][drive/100],
  ['','Wrist in','Wrist out','Pitch +','Pitch −'][wrist/100]
 ].filter(Boolean);
 if(!parts.length)return null;
 return {
  name:parts.join(' · '),
  different:Boolean(changed),
  title:'Learned option · '+parts.join(' · ')+(changed?' · adjusted input':' · unchanged input this frame')
 };
}


// Decompose millimetre film coordinates on the original checker-to-puck
// axis. Both frames have the same stick hand, so its mirror sign cancels.
function separation(origin,now){
 const unit=(x,z)=>{const n=Math.hypot(x,z);return n>0?[x/n,z/n]:[0,0]};
 const direction=unit(origin[0]-origin[43],origin[2]-origin[45]);
 const [a,b]=unit(origin[10],origin[11]),[u,v]=unit(now[10],now[11]);
 const dot=(x,z)=>(x*direction[0]+z*direction[1])/1000;
 function part(k){
   const x=origin[k]-origin[7],z=origin[k+2]-origin[9];
   const right=x*b-z*a,along=x*a+z*b;
   const tx=now[7]+right*v+along*u,tz=now[9]-right*u+along*v;
   return {ghost:[tx/1000,tz/1000],body:dot(tx-origin[k],tz-origin[k+2]),hand:dot(now[k]-tx,now[k+2]-tz)};
 }
 const puck=part(0),blade=part(15);
 const gap=q=>Math.hypot(q[0]-q[43],q[2]-q[45])/1000;
 return {...puck,reach:blade.hand,gap:gap(now)-gap(origin)};
}

function roomButtons(){
 const host=$('loop').closest('label');
 for(const [id,label,add] of [['room','Check arrives',0],['roomAfter','+0.25 s',25]]){
   const btn=document.createElement('button');
   btn.type='button';btn.id=id;btn.textContent=label;
   btn.onclick=()=>{if(Number.isInteger(selection?.room)){start(false);move((selection.room+add)/100)}};
   host.before(btn);
 }
}

function roomMark(clip,index,P,disk,path,c,badge) {
 const j=selection?.room;
 if(!Number.isInteger(j)||index<j||index>j+25||!clip.track[j])return;
 const cm=x=>(x<-.005?'−':x>.005?'+':'')+Math.abs(Math.round(x*100));
 const q=clip.track[index];
 const data=separation(clip.track[j],q);
 const carried=clip.hold.slice(j,index+1).every(Boolean);
 const stamp=carried?'Skate '+cm(data.body)+'    Puck '+cm(data.hand)+'    Blade '+cm(data.reach)+' cm':'Control interrupted';
 badge(19,63,stamp,null,carried?'#683997ec':'#76331fec');
 if(!carried)return;
 const mark=P(data.ghost[0],q[1]/1000,data.ghost[1]);
 const puck=P(q[0]/1000,q[1]/1000,q[2]/1000);
 if(!mark||!puck)return;
 c.save();
 c.setLineDash([7,5]);
 path([mark,puck],'#6e399a',4);
 disk(mark,Math.max(12,Math.min(34,mark[2]*.17)),'#ce9ded30','#6e399a',3.6);
 c.restore();
}

// Follow the selected skater, whose pose starts at field 7 in each decoded clip.
// A puck travelling faster than its pursuer can create separation even when
// the skater is closing at full speed. Only project the player's movement here.
function pursuitMeter(frame,previous){
 const dx=frame[0]-frame[7], dz=frame[2]-frame[9], gap=Math.hypot(dx,dz);
 const distance=gap/1000;
 if(!previous||gap<100) return {distance,toward:null};
 const vx=frame[7]-previous[7], vz=frame[9]-previous[9], travel=Math.hypot(vx,vz);
 if(travel<1) return {distance,toward:frame[6]<50?0:null};
 // The simulator gives current speed. Reconstruct its horizontal direction from
 // the latest displacement. A rounded millimetre track alone can overstate speed.
 const cosine=Math.min(1,Math.max(-1,(vx*dx+vz*dz)/(gap*travel)));
 return {distance,toward:frame[6]/1000*cosine};
}

// Decode the defender view. The opponent's blade starts at 43.
// Measure with the same horizontal goal distance and 3D stick gap as review.py.
function reliefMeter(frame,side) {
 const dx=frame[0]-frame[43],dy=frame[1]-frame[44],dz=frame[2]-frame[45];
 const sign=side?1:-1;
 const x=frame[0]/1000,z=frame[2]/1000-sign*40.25924;
 return {gap:Math.hypot(dx,dy,dz)/1000,depth:Math.hypot(x,z)};
}

function reliefMark(clip,index,P,path,c,badge) {
 const t=clip.relief;
 if(!Number.isInteger(t)||index<t-30||index>=t+100)return;
 const q=clip.track[index],side=clip.slots[0]===5;
 const r=reliefMeter(q,side);
 const stamp='Attacker’s blade  '+r.gap.toFixed(2)+' m     To goal  '+r.depth.toFixed(2)+' m';
 badge(19,63,stamp,null,'#3c3468ed');
 const blade=P(q[43]/1000,q[44]/1000,q[45]/1000);
 const puck=P(q[0]/1000,q[1]/1000,q[2]/1000);
 if(!blade||!puck)return;
 c.save();c.setLineDash([8,6]);path([blade,puck],'#8841ac',4);c.restore();
}

// Three proposed requests and at most nine more easing back into the live wrist.
// Commands are intentions. Contact badges use measured hits on the actual blade.
function wristTurn(key,tick,changed) {
 const which=-key/100-20,i=tick/100;
 if(!Number.isInteger(which)||which<1||which>15||!Number.isInteger(i)||i<1||i>12)return null;
 const names=['','Hold','Short sweep','Short sweep','Wide sweep','Wide sweep',
    'Roll and sweep','Roll and sweep','Roll and sweep','Roll and sweep',
    'Diagonal','Diagonal','Diagonal','Diagonal','Pitch','Pitch'];
 const name=i<=3?names[which]+' · '+i+'/3':'Follow · '+(i-3)+'/9';
 const detail=i<=3?'The skater chose a three-step touch.':'Easing back toward the current wrist request.';
 return {name,different:!!changed,title:detail+(changed?' Input changed.':' The ordinary input matched.')};
}

function quietReach(code,risk,reader,applied) {
 const bits=code/100;
 if (!Number.isInteger(bits)||bits<1||bits>7) return null;
 const axes=['roll','pitch','yaw'].filter((_,i)=>bits&(1<<i)).join(' + ');
 const detail=applied?'The skater slowed an immediate reversal.':'The wrist was free to react.';
 return {name:(applied?'Settle ':'Free ')+axes,different:!!applied,
   title:detail+' Reach or close approach '+risk+'%. Original touch estimate '+reader+'%. Actual contacts are marked on the timeline.'};
}

function visiblePlan(key,own,grip,moved){
 // The loss model is conditional on having the puck. A high value on
 // a chase says nothing about the likelihood of taking possession.
 if(key===-4000&&!moved&&(own<=54||grip<=50))return 0;
 return key;
}
if (typeof module !== 'undefined') module.exports={visiblePlan,checkEvents,nextSecond,sparring,separation,pursuitMeter,reliefMeter,wristTurn,quietReach};

function breakoutClock(card,events){
 let bar=card.el.querySelector('.breakout-steps');
 if(!bar){
   bar=document.createElement('div');bar.className='breakout-steps';
   card.el.querySelector('.mini').after(bar);
 }
 bar.replaceChildren();
 const label=document.createElement('small');
 label.textContent=events.length?'Jump to':'No direct interruption';
 bar.append(label);
 for(const row of events){
   const step=(name,t,won=false)=>{
     if(!Number.isInteger(t))return;
     const b=document.createElement('button');b.type='button';
     b.textContent=name+' '+(t/100).toFixed(2);
     if(won)b.className='won';
     b.onclick=()=>{start(false);move(t/100)};
     bar.append(b);
   };
   step('Poke',row.tick);
   step('Hold starts',row.start);
   step('In space',row.stride);
   step('Up ice',row.breakoutAt,true);
   if(row.clear)step('Denied 1 s',row.tick+99,true);
   step('Rival back',row.regained);
 }
}
