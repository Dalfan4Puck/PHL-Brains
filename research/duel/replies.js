"use strict";
function replyTable(panel,role) {
 const n=D.replies.length;
 if(!$('decisionBar')){
   const style=document.createElement('style');
   style.textContent=`
    .filters label:has(#filter),.filters label:has(#series),.filters label:has(#loop){display:none}
    .thought{display:none!important}
    #decisionBar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:5px 0}\n    .tools{flex-wrap:wrap}.tools #decisionBar{width:100%} #decisionBar button[hidden]{display:none}
    #decisionBar .example{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:#486680;font-weight:750}
    #decisionBar button[aria-pressed=true]{color:white;background:#133e68;border-color:#133e68}
    #decisionBar button{min-height:34px;font-size:13px}
    #decisionBar select{max-width:128px}
    #board{display:grid;grid-template-columns:minmax(460px,1.3fr) 1fr;gap:26px;border:1px solid #cedbe6;border-radius:12px;background:white;padding:16px;margin:16px 0}
    #board h2{font-size:17px;margin:0 0 6px}
    #board p{font-size:13px;color:#46627c;line-height:1.5;margin:6px 0}
    #surface{display:grid;grid-template-columns:66px repeat(7,1fr);gap:3px;align-items:stretch}
    #surface button{line-height:1.2;min-width:0;min-height:34px;padding:5px 0;border:0;border-radius:4px;font-size:13px;font-variant-numeric:tabular-nums}
    #surface button[aria-pressed=true]{outline:2px solid #172c45;outline-offset:0}
    #surface .name{font-size:11px;font-weight:680;align-self:center;text-align:center;color:#486782}
    #surface .name.rowname{text-align:left}
    #surface .name.current{color:#0b3154;text-decoration:underline}
    #board .unit{display:inline-block;padding:3px 8px;font-size:12px;font-weight:700;border-radius:4px;margin:4px 5px 4px 0}
    #readout strong{display:block;font-size:19px;margin:8px 0;color:#163f67}
    #readout{border-top:1px solid #ccdce9;padding-top:5px}
    #readout b{color:#173453}
    .blind #board,.blind #decisionBar,.blind #note{display:none}
    @media(max-width:850px){#board{display:flex;flex-direction:column;padding:12px;gap:12px}}
    @media(max-width:560px){#surface{grid-template-columns:49px repeat(7,minmax(0,1fr));gap:2px}
    #surface .name{font-size:10px;overflow-wrap:anywhere}#surface button{font-size:10px}
    #decisionBar .example{display:none}#decisionBar button{font-size:11px;padding:5px 7px}#board{padding:9px}}
   `;
   document.head.appendChild(style);
   const bar=document.createElement('div');bar.id='decisionBar';
   bar.innerHTML='<span class="example">Try this play</span><button id="tryCheck">1 · Defender challenges</button><button id="tryReply">2 · Carrier responds</button><button id="tryStrip" hidden>Takeaway</button><label>Attack <select id="attackMove"></select></label><label>Defense <select id="defendMove"></select></label>';
   document.querySelector('.tools').after(bar);
   D.replies.forEach((name,i)=>{for(const item of ['attackMove','defendMove'])$(item).add(new Option(name,i))});
   const board=document.createElement('section');board.id='board';
   board.innerHTML='<div><h2>Possession after the decision</h2><p>Rows are attack options. Columns are defense options. Select any cell to watch.</p><div id="surface"></div></div><aside><h2>Who controlled the puck longer?</h2><p><span class="unit" style="background:#d1e9f9;color:#15547a">+ Attack</span> <span class="unit" style="background:#fbe1d2;color:#8a3917">− Defense</span> Each cell shows the difference in seconds. Loose time helps neither side.</p><div id="readout"></div></aside>';
   document.querySelector('.player').after(board);
 }
 const [a,b]=panel.example;
 const set=(i,j,ref)=>{
   panel.pick=[i,j,ref];choose(pos,true);
 };
 if(!panel.pick){
   const params=new URL(location.href).searchParams;
   const get=(k,base)=>/^[0-6]$/.test(params.get(k))?Number(params.get(k)):base;
   panel.pick=[get('attack',0),get('defense',b),0];
 }
 const [i,j,ref]=panel.pick;
 const k=i*n+j;
 const strips=panel.cells.map((x,b)=>({x,b})).filter(({x,b})=>x.strip&&b%n!==0).sort((u,v)=>Number(v.x.save)-Number(u.x.save)|| (v.x.protect-panel.cells[v.b-v.b%n].protect)-(u.x.protect-panel.cells[u.b-u.b%n].protect));
 const strip=$('tryStrip');
 strip.hidden=!strips.length;
 if(strips.length) {
   const pin=strips[0].b,right=pin%n;
   strip.textContent=strips[0].x.save?'Emergency recovery':'Clean takeaway';
   strip.onclick=()=>set(Math.floor(pin/n),right,pin-right);
   strip.setAttribute('aria-pressed',k===pin&&ref===pin-right);
 }
 $('tryCheck').onclick=()=>set(0,b,0);
 $('tryReply').onclick=()=>set(a,b,b);
 $('tryCheck').setAttribute('aria-pressed',i===0&&j===b&&ref===0);
 $('tryReply').setAttribute('aria-pressed',i===a&&j===b&&ref===b);
 $('attackMove').value=String(i);$('defendMove').value=String(j);
 $('attackMove').onchange=()=>set(Number($('attackMove').value),j,j);
 $('defendMove').onchange=()=>set(i,Number($('defendMove').value),i*n);
 const surface=$('surface');
 surface.replaceChildren();
 function name(title,row,active){
   const e=document.createElement('span');
   e.textContent=title;e.className='name'+(row?' rowname':'')+(active?' current':'');surface.append(e);
 }
 name('A / D',true,false);D.replies.forEach((title,w)=>name(title,false,w===j));
 const seconds=t=>(t/100).toFixed(2);
 const fmt=t=>(t===0?'':t>0?'+':'−')+seconds(Math.abs(t));
 for(let u=0;u<n;u++){
   name(D.replies[u],true,u===i);
   for(let v=0;v<n;v++){
     const m=panel.cells[u*n+v],z=m.margin;
     const e=document.createElement('button');e.textContent=fmt(z);
     e.setAttribute('aria-pressed',u===i&&v===j);
     e.title='Attack '+D.replies[u]+', defense '+D.replies[v]+' · '+fmt(z)+' s';
     e.setAttribute('aria-label',e.title);
     e.style.background=z===0?'#edf1f5':(z>0?'rgba(48,157,220,':'rgba(237,123,55,')+(.10+.44*Math.abs(z)/100)+')';
     e.style.color=z<0?'#783718':'#0e476b';
     e.onclick=()=>set(u,v,u===0?0:v);surface.appendChild(e);
   }
 }
 const m=panel.cells[k],left=panel.cells[ref];
 const details=cell=>'<p>Attack <b>'+seconds(cell.attack)+' s</b> · Defense <b>'+seconds(cell.protect)+' s</b> · Loose / other <b>'+seconds(cell.ticks-cell.attack-cell.protect)+' s</b></p>';
 $('readout').innerHTML='<b>Left · '+D.names[ref].replace('|',' / ')+'</b>'+details(left)+'<b>Right · '+D.names[k].replace('|',' / ')+'</b>'+details(m)+'<strong>'+fmt(m.margin-left.margin)+' s change for attack</strong><p>'+(m.save?'Emergency recovery':m.clear?'Emergency clearance':m.strip?'Clean takeaway':m.interrupt?'Direct disruption':'No direct disruption')+' on the right. Changed inputs &nbsp; '+m.changes.join(' / ')+'.</p>';
 const shot=role==='attacking'?'carrier':'defender';
 selection.note='From '+seconds(panel.clock)+' s, attack / defense on the left use '+D.names[ref].replace('|',' / ')+'. On the right they use '+D.names[k].replace('|',' / ')+'. Following the '+shot+'.';
 selection.jump=Math.max(0,panel.clock/100-.32);
 return [ref,k];
}
