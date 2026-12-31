// Loss and hold are different events. A single tick of regained control
// ends this search even if the next opposing hold comes shortly afterwards.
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
   const text=hold!==null?won+' holds from '+(hold/100).toFixed(2)+' s':
     regained>=0?lost+' back after '+duration(regained-t):'No settled hold before the end';
   rows.push({t,hold,grip,lost,both,regained:regained<0?null:regained,check,
     disruption:!!hit,takeaway,text:credit+' · '+text+(both?' · Both '+duration(both):'')});
 }
 return rows;
}

function clocks(card,video,entry,k) {
 const panel=card.el.querySelector('.clocks');
 const rows=[1-entry.carrier,entry.carrier].flatMap(side=>checkEvents(video.rows[side],
   entry.data[k][side===entry.carrier?'attacking':'defending'],
   side?'Red':'Blue',side?'Blue':'Red'));
 panel.replaceChildren();
 if(!rows.length){panel.textContent='No loss of control.';return}
 const pick=document.createElement('select');
 pick.setAttribute('aria-label','Loss of control');
 rows.forEach(({t,lost},i)=>pick.add(new Option(lost+' loses · '+(t/100).toFixed(2)+' s',i)));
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
   summary.textContent=a.text;
   loss.textContent=pick.selectedIndex?'Loss':'First loss';
 };
 pick.onchange=()=>{show();loss.click()};
 panel.append(pick,loss,grip,summary);
 show();
}

if (typeof module !== 'undefined') module.exports={checkEvents};
