// Optional cross-study navigation for an offline compilation of paired shifts.
function studyPage(studies) {
 const index = Number(new URL(location.href).searchParams.get('study'));
 const current = Number.isInteger(index) && studies[index] ? index : 0;
 const item = studies[current];
 const make = (tag, text) => {
   const el = document.createElement(tag);
   if (text !== undefined) el.textContent = text;
   return el;
 };
 const options = $('scope');
 const labels = {
   share: 'Control %', loose: 'Unclaimed', sustained: 'Shifts held 1 s', breakout: 'Shifts with 2 m exit',
   lateWonFull: 'Late win shifts', lateClearFull: 'Late clear shifts',
   control: 'Possession', attackingTime: 'Rival possession', moving: 'Moving with puck',
   skating: 'Free carry', pushing: 'Pinned carry', escape: 'Shifts with escape', moves: 'Full sweeps',
   flicks: 'Sharp reversals', denials: 'Disruptions', wins: 'Clean takeaways',
   direct: 'Shifts disrupted', strip: 'Shifts with a steal',
   lostClean: 'Shifts losing to a check', lastResort: 'Shifts stopped from behind', danger: 'Time beaten in danger',
   wall: 'At the boards', shots: 'Shots', targets: 'On target', theirTargets: 'Against on target',
   result: 'Goals for – against',
 };
 const time = new Set(['loose','control','attackingTime','moving','skating','pushing','danger','wall']);
 for (const [k, trial] of studies.entries()) {
   const a = make('a', trial.name);
   a.href = '?study='+k;
   if (k === current) a.setAttribute('aria-current','page');
   $('topics').append(a);
 }
 const tab = $('topics').children[current];
 const showTab = () => {
   const nav = $('topics');
   nav.scrollLeft = Math.max(0, tab.getBoundingClientRect().left - nav.getBoundingClientRect().left +
     nav.scrollLeft + (tab.offsetWidth - nav.clientWidth) / 2);
 };
 showTab();
 window.addEventListener('resize', showTab);
 let series = 0;
 function show(key = series) {
   series = key;
   const who = item.role === 'carrier' ? 0 : 1;
   const names = item.doc.pairs[key].slice(0,2).map(i=>item.doc.names[i].split('|')[who]);
   const g = item.groups[key][options.value];
   const fmt = (field, j, brief = false) => {
     if (field === 'result') return g.score.gf[j]+'–'+g.score.ga[j];
     const value = g.score[field][j];
     if (field === 'share') return value.toFixed(brief ? 1 : 2)+'%';
     if (!time.has(field)) return String(value);
     return value.toFixed(brief ? 0 : 2)+'s';
   };
   if ($('scopeHelp')) $('scopeHelp').hidden = !g.score.share;
   $('fixture').textContent = 'Starting '+item.role+' · '+names.join(' → ');
   $('sample').textContent = g.n+' paired shifts · '+g.games+' source games';
   $('quick').replaceChildren();
   for (const field of item.main) {
     const tile = make('div');
     const values = make('strong');
     values.append(make('em',fmt(field,0,true)),make('i','→'),fmt(field,1,true));
     tile.append(make('span',field === 'result' ? 'Goals F–A' : labels[field]),values);
     $('quick').append(tile);
   }
   const row = (tag, values) => {
     const tr = make('tr');
     for (const text of values) tr.append(make(tag,text));
     return tr;
   };
   $('headerStats').replaceChildren(row('th',['Starting '+item.role,...names]));
   $('rowsStats').replaceChildren(...Object.keys(labels).filter(f=>f==='result'||g.score[f]).map(f=>row('td',[labels[f],fmt(f,0),fmt(f,1)])));
 }
 options.addEventListener('change',()=>show());
 $('details').addEventListener('click',()=>{
   const closed = !$('detail').hidden;
   $('detail').hidden = closed;
   $('details').setAttribute('aria-expanded',String(!closed));
   $('details').textContent = closed ? 'All stats ＋' : 'Less −';
 });
 return {index:current, item, show};
}
