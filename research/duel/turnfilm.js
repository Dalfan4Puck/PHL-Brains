// Two simultaneous views of one real CTU shift. Each skater has their own estimate.
"use strict";

function bothSeats() {
  for(const id of ['series','role','filter','blind']) $(id).closest('label').hidden=true;
  $('blind').checked=false;
  const end=$('loop').closest('label');
  for(const [key,title] of [['hit','Check'],['start','Control'],['gap','First gap'],['next','Next owner']]) {
    const b=document.createElement('button');
    b.type='button'; b.id='win-'+key; b.textContent=title;
    b.onclick=()=>{const t=D.panels[index][key]; if(t!=null){start(false);move(t/100)}};
    end.before(b);
  }
}

function differentEyes(clip,section,side,movie,card) {
  const defender=side!==section.carrier;
  const color=side?'Blue':'Red';
  clip.name=color+' · '+(defender?'won the puck':'lost the puck');
  const stamp=t=>(t/100).toFixed(2)+' s';
  for(const key of ['hit','start','gap','next']){
    const b=$('win-'+key), t=section[key];
    b.disabled=t==null;
    b.title=t==null?'Outside this recording':'Jump to '+stamp(t);
  }
  let line=card.el.querySelector('.gripClock');
  if(!line){
    line=document.createElement('div');line.className='gripClock';
    line.style.cssText='padding:7px 12px;background:#f3f7fb;color:#214365;display:flex;flex-wrap:wrap;gap:5px 15px;align-items:center;font:600 13px/1.25 system-ui;font-variant-numeric:tabular-nums';
    line.innerHTML='<span></span><span></span><span style="margin-left:auto"></span>';
    card.el.querySelector('.thought').after(line);
  }
  const [claim,contact,duration]=line.children;
  const controller=movie.rows[side];
  const last=[],since=[];
  for(let j=0;j<controller.hits.length;j++){
    last.push(controller.hits[j]?j:(j?last[j-1]:-1));
    since.push(controller.hold[j]?(j?since[j-1]+1:1):0);
  }
  contact.title='Time since this skater’s last recorded stick contact. The control clock can expire even with the puck close.';
  claim.title='Control from recorded physics, after this action. The read above is what the skater estimated before acting.';
  duration.title='Length of the current continuous hold. A single tick without control restarts this clock.';
  card.odds=i=>{
    claim.textContent=since[i]?'In control':controller.opp[i]?'Opponent controls':'Loose';
    claim.style.color=since[i]?'#00614f':controller.opp[i]?'#9a3a29':'#526278';
    contact.textContent=last[i]<0?'No contact yet':last[i]===i?'Touch now':'Touch '+stamp(i-last[i])+' ago';
    duration.textContent='Hold '+stamp(since[i]);
  };
}
