// All four recordings are indexed by the same opening and use one 100 Hz clock.
function fourRows(){
 const mode=$('filter').value, series=Number($('series').value), role=$('role').value;
 const {sets,keys}=D.cross;
 const picks=mode==='reel'?D.highlights:D.panels.map(p=>({key:p.key}));
 const lookup=new Map(D.panels.map((p,n)=>[p.key,n]));
 return picks.flatMap(p=>{
   const n=lookup.get(p.key);
   const section=D.panels[n];
   const trace=sets[series].reading[p.key];
   if(mode==='aligned'&&!keys.includes(p.key))return [];
   if(mode==='trailing'&&section.kind!=='trailing')return [];
   if(mode==='goal'&&!section.data.some(s=>s.attacking.gf||s.defending.gf))return [];
   if(mode==='strip'&&!section.data.some(s=>s.defending.strip||s.attacking.strip))return [];
   if(mode==='late'&&!section.data.some(s=>s.defending.urgent))return [];
   if(mode==='moves'&&!section.data.some(s=>s.defending.moves&&s.attacking.moves))return [];
   if(mode==='escape'&&!section.data.some(s=>s.attacking.escape))return [];
   const title=p.title||section.title+'  ·  '+kindName[section.kind]+'  ·  '+(section.carrier?'Blue':'Red')+' starts';
   const jump=trace.acted&&!trace.early?Math.max(0,trace.tick/100-.4):0;
   return [{n,key:p.key,trace,title,role,series,jump}];
 });
}
function fourSetup(url){
 const s=D.cross, series=$('series'), filter=$('filter');
 document.querySelector('.filters').classList.add('fourFilters');
 series.closest('label').hidden=true;
 filter.replaceChildren();
 for(const [key,label] of [
   ['reel','Selected shifts'],['all','All '+s.total+' starts'],['aligned','Both skills active · '+s.keys.length],
   ['strip','Clean takeaway'],['late','Emergency play'],['trailing','Start behind'],['escape','Escaped pressure'],
   ['moves','Both players stickhandle'],['goal','Goal scored']
 ])filter.add(new Option(label,key));
 filter.querySelector('[value="reel"]').disabled=!D.highlights.length;
 filter.value=!D.highlights.length||url.searchParams.has('key')||url.searchParams.has('series')?'all':'reel';
 const zone=document.createElement('section');zone.id='four';
 zone.innerHTML='<div class="swap"><div id="whoChanges"><span>Change the</span></div><div id="against"><span>Play against</span></div><div id="trace"></div></div><div class="ledger"><div id="summary"></div><div id="scores"></div></div>';
 document.querySelector('.filters').before(zone);
 const side=()=>s.sets[Number(series.value)].role;
 if(!url.searchParams.has('series'))series.value='3';
 const setFocus=()=>{$('role').value=side()==='carrier'?'attacking':'defending'};
 if(!url.searchParams.has('role'))setFocus();
 function swap(change){
   const player=side()==='carrier', alt=Number(series.value)>=2;
   const which=change('carrier',player)?1:0;
   const next=change('other',alt)?(which?2:3):which;
   if(next===Number(series.value))return;
   const switching=s.sets[next].role!==side();
   series.value=String(next);
   if(switching)setFocus();
   choose(pos,playing,true);
 }
 function button(parent,label,fn){
   const b=document.createElement('button'); b.textContent=label;
   b.onclick=fn; $(parent).append(b);
 }
 for(const [j,label] of ['Defender','Carrier'].entries()){
   button('whoChanges',label,()=>swap((what,old)=>what==='carrier'?!!j:old));
 }
 for(let j=0;j<2;j++)button('against','',()=>swap((what,old)=>what==='other'?!!j:old));
 series.onchange=()=>{setFocus();choose(pos,playing,true)};
 $('role').onchange=()=>choose(pos,playing,true);
 filter.onchange=()=>list(selection?.key,playing);
}
function fourNote(s,p){
 const row=D.cross.sets[s.series];
 const [a,b]=choices[s.series];
 const defended=row.role==='defender', slot=defended?'defending':'attacking';
 const name=(p.carrier^Number(defended))?'Blue':'Red';
 const [l,r]=[a,b].map(i=>p.data[i][slot]);
 const read=t=>t.early?'The recordings diverge before the first new input. Do not attribute this play to the new skill.':
    t.acted?'The first different request can take effect at '+(t.tick/100).toFixed(2)+' s.':
    t.same?'The inputs and physics match throughout.':'No different command is recorded.';
 const summary=name+' goes from '+(l.control/100).toFixed(2)+' to '+(r.control/100).toFixed(2)+' s of control on this shift.';
 return read(s.trace)+' '+summary+' '+(s.trace.early?'':describe(l,r,slot));
}
function showFour(s,p){
 const row=D.cross.sets[s.series], c=row.counts;
 const offense=row.role==='carrier';
 const set=(id,j)=>{
    for(const [i,b] of [...$(id).querySelectorAll('button')].entries())b.setAttribute('aria-pressed',String(j===i));
 };
 const them=$('against').querySelectorAll('button');
 them[0].textContent='Switch';them[1].textContent=offense?D.cross.defender:D.cross.carrier;
 set('whoChanges',+offense);set('against',+(s.series>=2));
 const t=s.trace;
 $('trace').textContent=t.early?'Early drift · review only':t.acted?'First change   '+(t.tick/100).toFixed(2)+' s':'Same commands';
 $('trace').classList.toggle('flagged',t.early);
 const el=(tag,name)=>{const v=document.createElement(tag);v.textContent=name;return v};
 const roleName=offense?'Carrier':'Defender';
 $('summary').replaceChildren(el('b',roleName+'  ·  Switch → '+row.target),el('small',D.cross.total+' starts   /   '+D.cross.games+' games   /   '+row.flags+' early differences'));
 $('scores').replaceChildren();
 const tiles=[
  ['Control',c.control.map(t=>(t/100).toFixed(2)+'s')],
  ['Rival control',c.attackingTime.map(t=>(t/100).toFixed(2)+'s')],
  offense?['Escapes',c.escape]:['Clean wins',c.strip],
  offense?['Full moves',c.moves]:['Late wins + clears',c.lateWin.map((v,i)=>v+' + '+c.lateClear[i])],
  ['Goals for–against',c.gf.map((v,i)=>v+'–'+c.ga[i])]
 ];
 for(const [label,values] of tiles){
   const tile=el('div',''), text=el('strong','');
   text.append(el('span',values[0]),el('i','→'),el('b',values[1]));
   tile.append(el('small',label),text);$('scores').append(tile);
 }
 const ci=row.interval.map(v=>(v/100).toFixed(2));
 $('summary').title='Change in possession margin per start, paired 95% interval from '+ci[0]+' to '+ci[1]+' seconds.';
}
