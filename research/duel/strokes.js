"use strict";

function strokeSetup() {
  for(const id of ['series','filter','role','blind']) $(id).closest('label').hidden=true;
  $('blind').checked=false;
  $('filter').value='reel';
  const nav=document.createElement('section');
  nav.id='paths';
  nav.setAttribute('aria-label','Alternative trajectories');
  nav.innerHTML='<div class="tip"><strong>Net control change</strong><span id="range"></span><button id="instant">Freeze decision</button><button id="same">Regular again</button></div><div class="samples"></div>';
  const css=document.createElement('style');
  css.textContent=`
#paths{display:grid;grid-template-columns:185px 1fr;gap:14px;margin:5px 0 13px}
#paths .samples{display:grid;grid-template-columns:repeat(6,1fr);gap:4px}
#paths button{height:auto;font-size:13px;min-height:32px;border-radius:7px;padding:5px}
#paths .tip{display:grid;grid-template-columns:1fr 1fr;gap:5px;color:#596d7a;font-size:12px}
#paths .tip strong,#paths .tip span{grid-column:1/-1}
#paths .tip strong{color:#163451;font-size:15px}
#paths .samples button{display:grid;grid-template-columns:40px 1fr;align-items:center;text-align:left;background:#fff;color:#405363;line-height:1.18}
#paths button svg{width:40px;height:40px;color:#168581}
#paths .value{display:block;color:#1c3681;font-weight:750;font-size:15px;font-variant-numeric:tabular-nums}
#paths .down{color:#a0374e}
#paths button[aria-pressed=true]{background:#133f6d;color:white;border-color:#123658}
#paths button[aria-pressed=true] .value{color:#fff}
#paths button[aria-pressed=true] svg{color:#75e1d3}
#paths button:hover{border-color:#0875ac}
.thought{display:none!important}
.afterPick{background:#f4f8fb;display:grid;grid-template-columns:1.3fr 1fr 1fr 1fr;align-items:center;padding:7px 12px;gap:3px;font-size:12px;color:#44576a}
.afterPick b{display:block;font-weight:750;font-variant-numeric:tabular-nums;color:#162f46;font-size:15px}
.afterPick .kept b{color:#007362}.afterPick .their b{color:#963e43}
@media(max-width:530px){.afterPick{padding:5px 7px;font-size:11px}.afterPick b{font-size:13px}}
@media(max-width:950px){#paths{grid-template-columns:1fr;gap:6px}#paths .tip{display:flex;align-items:center;flex-wrap:wrap}#range{margin-right:auto}}
@media(max-width:760px){#paths .samples{grid-template-columns:repeat(4,1fr)}#paths .samples button{grid-template-columns:27px 1fr}#paths button svg{width:27px;height:34px}#paths .value{font-size:12px}#paths .samples button{font-size:11px}#paths .tip strong{font-size:13px}}
@media(max-width:420px){#paths .samples button{grid-template-columns:1fr;text-align:center}#paths button svg{display:none}#range{font-size:11px}}
`;
  document.head.append(css);
  $('grid').before(nav);
  $('instant').onclick=()=>{start(false);move(D.panels[index].at/100)};
}

function strokeOptions(s) {
  const compare=k=>{
    s.chosen=k;
    choose(pos,true);
  };
  const margin=r=>r.own-r.rival;
  const gain=r=>margin(r)-margin(s.results[0]);
  const seconds=v=>(v<0?'−':v>0?'+':'')+(Math.abs(v)/100).toFixed(2);
  const holder=document.querySelector('#paths .samples');
  holder.replaceChildren();
  $('range').textContent='After '+(s.at/100).toFixed(2)+' s · compared with the left';
  for(const k of [5,1,9,6,2,10,7,3,11,8,4,12]){
    const r=s.results[k],g=gain(r);
    const xy=s.paths[k].map(([x,y])=>[20+x*.119,22-y*.119]);
    const pts=[[20,22],...xy].map(p=>p.join(',')).join(' ');
    const b=document.createElement('button');
    b.type='button';
    const path=D.names[k]+(s.selected===k?' ★':'');
    b.innerHTML='<svg viewBox="0 0 40 40" aria-hidden="true"><circle cx="20" cy="22" r="2" fill="currentColor" opacity=".55"/><polyline points="'+pts+'" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/><circle cx="'+xy[2][0]+'" cy="'+xy[2][1]+'" r="3" fill="currentColor"/></svg><span>'+path+'<span class="value '+(g<0?'down':'')+'">'+seconds(g)+' s</span></span>';
    b.title='Planned blade motion relative to the skater, mirrored to the same hand. Puck control for '+(r.own/100).toFixed(2)+' s, rival '+(r.rival/100).toFixed(2)+' s.';
    b.setAttribute('aria-pressed',String(k===s.chosen));
    b.onclick=()=>compare(k);
    b.id='gesture-'+k;
    holder.append(b);
  }
  $('same').setAttribute('aria-pressed',String(s.chosen===13));
  $('same').onclick=()=>compare(13);
  for(const [k,pick]of [0,s.chosen].entries()){
    const panel=cards[k].el;
    let line=panel.querySelector('.afterPick');
    if(!line){
      line=document.createElement('div');
      line.className='afterPick';
      panel.querySelector('.thought').after(line);
    }
    const rec=s.results[pick];
    const fmt=t=>(t/100).toFixed(2)+' s';
    line.innerHTML='<span>After choice<b>'+fmt(rec.clock)+'</b></span><span class="kept">Ours<b>'+fmt(rec.own)+'</b></span><span class="their">Theirs<b>'+fmt(rec.rival)+'</b></span><span>Loose<b>'+fmt(rec.clock-rec.own-rec.rival)+'</b></span>';
  }
  const r=s.results[s.chosen];
  const outcome=r.goal>0?'Goal for. ':r.goal<0?'Goal against. ':r.take?'Clean takeaway. ':r.exit?'Late clearance. ':r.check?'Poke without a clean hold. ':'';
  const label=s.selected==null?'The initial choice shows the best outcome we measured among the alternatives. These are practice attempts.':s.selected?'★ marks the model’s choice here.':'The model kept the regular wrist here.';
  selection.note=outcome+'From the decision, '+(s.seat?'Blue':'Red')+' controls for '+(r.own/100).toFixed(2)+' s and the opponent for '+(r.rival/100).toFixed(2)+' s. '+(s.chosen===13?'Both skaters follow their usual policy again.':label);
  return [0,s.chosen];
}
