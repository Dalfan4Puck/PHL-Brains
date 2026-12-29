"use strict";
const $=id=>document.getElementById(id);
const make=(tag,name="",text="")=>{
  const el=document.createElement(tag);
  if(name) el.className=name;
  el.textContent=text;
  return el;
};
const add=(node,...children)=>{node.append(...children); return node};
const url="https://github.com/Dalfan4Puck/PHL-Brains";
const mark=i=>i?"b":"a";
const pct=v=>v==null?"—":(v*100).toFixed(1)+"%";
const ratio=(v,n)=>n?v+"/"+n:"—";
const number=v=>v==null?"—":v.toFixed(2);
const secs=n=>(n/100).toFixed(2)+" s";
const badge=(text,i)=>add(make("span"),make("i","mark "+mark(i)),text);
const set=(id,s)=>{$(id).textContent=s};
const title=s=>s.charAt(0).toUpperCase()+s.slice(1);
let active,labels,reference,windows,physics=false,similar=true;
const peerLink=pair=>"study/"+active.id+"-"+pair.start+".html";
const data=window.PHL_RESULTS;

function film(n=0,time=0){
  return "film/"+active.id+".html?shift="+(n+1)+"&time="+Math.max(0,time-1).toFixed(2);
}
function partner(r){
  return !r.solo&&r.mode!=="1v1"&&r.mode!=="1v1-g";
}
function promptFor(r){
  if(r.id==="route-duel")return "Both skaters use Route. Watch how they reach the puck behind the goal on D06.";
  if(r.id==="route-gather")return "Can the new route get a skater behind the net sooner and lead to a good shot?";
  if(r.id==="pickup-duel")return "Both players use Gather. Watch D02 for a battle along the boards and D06 for a puck trapped behind the net.";
  if(r.id==="gather-1v1"||r.id==="glide-1v1"||r.id==="gather-duel")return "Can a learned approach turn a loose puck into a moving carry and a shot?";
  if(r.stage==="control")return "How much changes when the same two players repeat the same starts?";
  const question={
    "1v0":"Can the skater keep control through a turn and release from both wings?",
    "1v0-g":"Can the skater move the goalie and find space high or wide?",
    "1v1":"Can the skater win the puck and protect it through the first challenge?",
    "1v1-g":"Can the skater shield the puck from a stick and create a shot?",
    "2v1-g":"Can the extra skater draw the defender and create an open shot?",
    "2v2-g":"Can a pass beat pressure and leave a teammate in control?",
    "3v2-g":"Can the short side close a lane without leaving the far post open?",
    "3v3-g":"Can the third skater get open and help a teammate escape pressure?",
    "4v4":"Can the team protect an empty net after losing the puck?"
  };
  return question[r.mode]||"How well do the bots control the puck, create chances and finish?";
}
function comparisonsFor(id){
  const rank=c=>c.second==="s5-control"?-1:c.second==="gather-1v1"?1:0;
  return (data.comparisons||[]).filter(c=>c.first===id||c.second===id).sort((a,b)=>rank(b)-rank(a));
}
function watchBoth(c){
  if(c.second==="gather-1v1")return c.page+"?start=D01&side=0";
  const where={"route-gather":"D06","stride-1v1":"D04","stride-2v2":"D03","stride-test":"T11","s5-control":"D04"}[c.second];
  return c.page+(where?"?start="+where+"&side="+(c.second==="stride-2v2"?"0":"1")+"&jump=1":"?jump=1");
}
function showScore(){
  const r=active,[a,b]=r.goals;
  set("question",promptFor(r));
  for(const a of document.querySelectorAll("[data-match]")){
    if(a.dataset.match===r.id)a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  set("format",lineup(r)+"  /  "+(r.stage==="control"?"repeat":r.stage));
  set("sample",r.shifts+(r.solo?" attempts":" shifts")+" · "+r.seconds.toFixed(1)+" s");
  $("teams").replaceChildren(make("span","name a",r.candidate),
    add(make("span","goals"),String(a),make("i","","–"),String(b)),make("span","name b",r.opponent));
  const [w,d,l]=r.wdl;
  set("wdl",r.brains[0]===r.brains[1]?"Identical brains · "+r.pairs.length+" starts, each played twice":r.candidate+" across "+r.pairs.length+(r.pairs.length===1?" start":" starts")+"  ·  "+w+" W   "+d+" D   "+l+" L");
  $("facts").replaceChildren();
  for(const [name,values] of [
    ["Time in control",r.common.map(m=>pct(m.rates.control))],
    ["Retained handles",r.common.map(m=>m.counts.kept)],
    [!partner(r)?"Shots from 8+ m on target":"Passes completed",!partner(r)?r.teams.map(x=>x.longTargets):r.common.map(m=>m.counts.passes)],
    ["On target / attempts",r.teams.map(m=>ratio(m.targets,m.shots))]
  ]){
    $("facts").append(add(make("div","fact"),make("b","",values[0]),make("span","",name),make("b","",values[1])));
  }
  $("watch").href=r.id==="route-duel"?film(10,4):r.id==="pickup-duel"?film(2):film();
  const alt=comparisonsFor(r.id)[0];
  $("repeat").hidden=!alt||!!windows;
  if(alt){
    $("repeat").href=watchBoth(alt);
    const other=data.runs.find(p=>p.id===(alt.first===r.id?alt.second:alt.first));
    set("repeat",r.brains[0]===other.brains[0]?"Watch both runs ↗":"Compare with "+other.candidate+" ↗");
  }
  $("across").hidden=!!windows||!$("repeat").hidden;
  $("peer").hidden=!windows;
  if(windows)$("peer").href=peerLink(active.pairs[0]);
}

function showShots(){
  const placed=active.teams.reduce((sum,t)=>sum+t.placed,0);
  const shots=active.shots.filter(e=>e.target);
  $("target").replaceChildren(make("div","box"));
  $("shotkey").replaceChildren(...labels.map((n,i)=>badge(n+" · "+active.teams[i].targets+" on target",i)));
  const unplaced=shots.filter(e=>!e.xy).length;
  set("placement",shots.length?placed+" of "+shots.length+" at an edge or high"+(unplaced?" · "+unplaced+" unlocated":""):"No measured placement");
  $("playShot").hidden=true;
  set("shotinfo",shots.length?"No target location recorded.":"No qualifying shot reached the target.");
  const points=[];
  const step=(increment)=>{
    const current=points.findIndex(p=>p.classList.contains("selected"));
    if(points.length)points[(current+increment+points.length)%points.length].onclick();
  };
  $("beforeShot").onclick=()=>step(-1);
  $("afterShot").onclick=()=>step(1);
  for(const e of shots){
    if(!e.xy)continue;
    const [x,y]=e.xy;
    const el=make("button","placement "+mark(e.actor));
    el.type="button";
    el.style.left=Math.min(100,Math.max(0,50+100*x/3.4382))+"%";
    el.style.bottom=Math.min(100,Math.max(0,100*y/1.6039))+"%";
    // Shots within 10 cm sit side by side. Left and bottom keep the recorded position.
    const near=shots.filter(s=>s.xy&&Math.hypot(s.xy[0]-x,s.xy[1]-y)<.1).sort((s,t)=>s.xy[0]-t.xy[0]);
    el.style.marginLeft=14*near.indexOf(e)-7*(near.length-1)+"px";
    const outcome=e.result==="keeper"?"keeper contact":e.result==="goal"?"goal":"crossing";
    const details=labels[e.actor]+" · "+e.start+" · "+e.time.toFixed(2)+" s · "+e.depth.toFixed(1)+" m out · "+outcome;
    const index=points.length;
    el.title=details;
    el.setAttribute("aria-label",details);
    const inspect=()=>{
      for(const dot of points){
        dot.classList.toggle("selected",dot===el);
        dot.setAttribute("aria-pressed",dot===el?"true":"false");
      }
      $("shotinfo").replaceChildren(make("span","",labels[e.actor]+" · "+outcome+" · "+e.depth.toFixed(1)+" m out"),
        make("b","",(index+1)+" of "+points.length+" · "+e.start+" · "+e.time.toFixed(2)+" s"));
      $("playShot").hidden=false;
      $("playShot").href=film(e.shift,e.time);
    };
    el.onclick=inspect;
    el.onfocus=inspect;
    $("target").append(el);
    points.push(el);
  }
  $("beforeShot").hidden=$("afterShot").hidden=points.length<2;
  if(points.length)points.at(-1).onclick();
}

const measures=[
  ["free","No clear control",true],
  ["unresolved","Loose outside completed plays",true],
  ["control","Time in control",true],
  ["keptControl","Carries held for 1 s",true],
  ["passesPerMinute","Passes completed / min"],
  ["keptPerMinute","Retained handles / min"],
  ["keptPerControl","Retained handles / 10 s in control"],
  ["consistency","Kept after a handle",true],
  ["attemptsPerMinute","Hard attempts / min"],
  ["targetsPerMinute","On-frame paths / min"],
  ["onFrame","On frame / hard attempt",true],
  ["placedPerMinute","Edge or high / min"],
  ["placement","Edge or high / on frame",true],
  ["cornersPerMinute","High corners / min"],
  ["rangePerMinute","On frame from 8+ m / min"]
];
function th(text,cls=""){
  const h=make("th",cls,text);
  h.scope="col";
  return h;
}
function row(name,values,formatted,limit,band,style){
  const header=make("th","",name);
  header.scope="row";
  const line=add(make("tr"),header);
  const rail=make("span","rail");
  rail.style.display="block";
  const coord=v=>100*v/limit+"%";
  const lane=add(make("td","plot"),rail);
  lane.setAttribute("aria-hidden","true");
  if(band){
    const region=make("span","band");
    region.style.left=coord(band.p25);
    region.style.width=coord(band.p75-band.p25);
    rail.append(region);
  }
  values.forEach((n,i)=>{
    if(n==null)return;
    const dot=make("i","mark "+mark(i));
    dot.style.left=coord(n);
    rail.append(dot);
  });
  line.append(lane,...formatted.map((v,i)=>make("td",mark(i),v)));
  if(band)line.append(make("td","range",style(band.p25)+" – "+style(band.p75)));
  $("rows").append(line);
}
function showMetrics(){
  const usePair=similar&&!!windows;
  const human=!physics&&(usePair?windows:reference);
  $("modepick").hidden=physics||!windows;
  $("near").setAttribute("aria-pressed",String(usePair));
  $("whole").setAttribute("aria-pressed",String(!usePair));
  $("recorded").setAttribute("aria-pressed",String(!physics));
  $("physical").setAttribute("aria-pressed",String(physics));
  const header=add(make("tr"),th("Measure"),th("","plot"),th(labels[0],"a"),th(labels[1],"b"));
  if(human)header.append(th("PHL middle 50%"));
  $("labels").replaceChildren(header);
  $("rows").replaceChildren();
  $("legend").replaceChildren(...labels.map(badge));
  if(physics){
    set("flowHelp","Actual simulation contacts. A keeper interception counts on target only if the incoming path was inside the goal. From forward control down, rows cover the two featured players. Backhand and forehand count only time with a clear blade face. Board and net time includes brief bumps.");
    const team=active.teams,players=active.players;
    const addRow=(name,source,key,den,fmt=String)=>{
      const values=source.map(t=>den?(t[den]?t[key]/t[den]:null):t[key]);
      const texts=source.map(t=>den?ratio(t[key],t[den]):fmt(t[key]));
      row(name,values,texts,den?1:Math.max(1,...values)*1.07);
    };
    addRow("Team contact control",team,"controlTicks",null,secs);
    if(partner(active))addRow("Clean transfers",team,"transfers");
    addRow("On target / attempts",team,"targets","shots");
    addRow("Edge or high / on target",team,"placed","targets");
    addRow("High corners",team,"corners");
    addRow("On target from 8+ m",team,"longTargets");
    addRow("On target at keeper contact",team,"keeperTargets");
    const goals=active.goals.map((g,i)=>({direct:active.direct[i],other:g-active.direct[i]}));
    addRow("Goals from tracked shots",goals,"direct");
    addRow("Other goals",goals,"other");
    addRow("Forward control",players,"controlTicks",null,secs);
    addRow("Forward moving with control",players,"movingTicks",null,secs);
    addRow("Longest forward carry",players,"longestTicks",null,secs);
    if(!active.solo)addRow("Forward control under pressure",players,"pressureTicks",null,secs);
    addRow("Forward kept after a move",players,"keptMoves","moves");
    addRow("Longest retained sequence",players,"longestSequence");
    addRow("Backhand contact time",players,"backhandTicks",null,secs);
    addRow("Forehand contact time",players,"forehandTicks",null,secs);
    if(!active.solo){
      addRow("Forward kept under pressure",players,"keptPressuredMoves","pressuredMoves");
      addRow("Forward turnovers",players,"turnovers");
    }
    addRow("Forward on target",players,"targets","shots");
    addRow("Forward sprint time",players,"sprintTicks",null,secs);
    addRow("Forward on boards",players,"wallTicks",null,secs);
    addRow("Forward on net frame",players,"netTicks",null,secs);
    addRow("Commands changed",players,"changed","decisions");
  }else{
    let context="Full-strength human ranges are omitted for this format.";
    if(human){
      const count=human.ranges.placement.n;
      context=usePair?human.windows.toLocaleString("en-US")+" comparable situations across "+human.games+" PHL games. Some end early.":"Full-strength play in "+human.games+" PHL games on "+active.game+". Shifts can favor different situations.";
      context+=" The bands show the middle half of game averages.";
      if(count<human.games)context+=" "+count+" games had an on-frame path to assess placement.";
    }
    set("flowHelp","One motion tracker for both teams. "+context);
    for(const [key,name,percent] of measures){
      if(!partner(active)&&key==="passesPerMinute")continue;
      const values=active.common.map(m=>m.rates[key]);
      const band=human?human.ranges[key]:null;
      const limit=percent?1:Math.max(.01,...values,band?band.p75:0)*1.1;
      const fmt=percent?pct:number;
      row(name,values,values.map(fmt),limit,band,fmt);
    }
  }
  if(human)$("legend").append(add(make("span"),make("i","swatch"),"PHL middle half"));
  $("legend").append(make("span","","Each row has its own scale."));
}

function showPairs(){
  const stops=$("stops");
  stops.replaceChildren();
  stops.hidden=!active.stops;
  if(active.stops){
    stops.append("Long stops by the boards, away from the puck · ");
    for(const [i,episodes] of active.stops.entries()){
      const total=episodes.reduce((s,e)=>s+e.frames,0)/30;
      if(i)stops.append("  /  ");
      const text=labels[i]+" "+total.toFixed(2)+" s";
      if(!episodes.length){stops.append(text);continue}
      const top=episodes.reduce((a,b)=>a.frames>=b.frames?a:b);
      const link=make("a","",text+" ↗");
      link.href=film(top.shift,top.frame/30);
      link.title="Watch the longest stop ("+(top.frames/30).toFixed(2)+" s)";
      stops.append(link);
    }
    if(active.stops.some(row=>row.length))stops.append(". Select a time to see the longest stop.");
  }
  set("caseHelp","Numbers read "+labels.join(" / ")+". "+(active.solo?"Each skater gets a separate attempt.":"Choose the color "+labels[0]+" wore."+ (windows?" Choose PHL for the human comparison.":"")));
  $("pairs").replaceChildren();
  for(const [i,p] of active.pairs.entries()){
    const heading=make("th");
    heading.scope="row";
    heading.append(make("span","",p.start),title(p.kind));
    const links=make("td");
    for(const s of [0,1]){
      const tag=active.solo?labels[s]:(s?"Blue":"Red");
      const a=make("a","",tag+" ↗");
      a.setAttribute("aria-label","Watch "+p.start+" "+tag);
      a.href=film(2*i+s);
      links.append(a);
    }
    if(windows){
      const a=make("a","compare-link","PHL ↗");
      a.setAttribute("aria-label","Compare "+p.start+" with a human play");
      a.href=peerLink(p);
      links.append(a);
    }
    $("pairs").append(add(make("tr"),heading,
      make("td","",p.goals.join(" – ")),
      make("td","",p.controlTicks.map(secs).join(" / ")),
      make("td","",p.handling.map(x=>ratio(...x)).join(" · ")),links));
  }
}
function showSource(){
  const r=active;
  const cmd=r.stage==="ladder"?"ladder":"play";
  const schedule=["development","practice"].includes(r.stage)?"dev":r.stage==="public test"?"test":r.stage==="skills"?"skills":null;
  let options=cmd==="ladder"?"":" --format "+r.mode+(schedule?" --set "+schedule:" --starts "+r.pairs.map(x=>x.start).join(" "));
  options+=" --seconds "+r.cap;
  const action="python -m phl_brains match "+cmd+" "+r.entries[0]+" --against "+r.entries[1];
  $("command").textContent=action+options+" --build "+r.game+" --tapes --out local/"+r.id;
  const file=(text,path)=>{
    const a=make("a","",text);
    a.href=url+"/blob/main/"+path;
    return a;
  };
  const brains=[...new Set(r.entries.filter(n=>n.endsWith(".json")))];
  $("details").replaceChildren(r.date+" · "+r.contributor+" · Puck "+r.game+" · CTU "+r.ctu+" S5. "+
      r.actions.toLocaleString("en-US")+" entrant decisions. "+(cmd==="ladder"?"This runs all ten stages. ":"")+
      "Follow the ",file("local setup guide","SANDBOX.md")," first.",
      ...brains.flatMap(n=>[" Public brain: ",file(n,n),"."]));
  const released=r.commit.startsWith("ctu-s5-");
  $("source").href=url+(released?"/tree/":"/commit/")+r.commit;
  set("source",released?"Source release":"Source commit");
  $("report").href=url+"/blob/main/progress/runs/"+r.id+".json";
}
function checkComparison(){
  const options=comparisonsFor(active.id);
  $("check").hidden=!options.length;
  if(!options.length)return;
  const order=options;
  const get=id=>data.runs.find(r=>r.id===id);
  const same=(a,b)=>a.brains[0]===b.brains[0];
  const name=c=>{
    const a=get(c.first),b=get(c.second);
    return same(a,b)?"Repeat "+a.candidate+" vs "+a.opponent:a.candidate+" → "+b.candidate+" vs "+a.opponent;
  };
  $("compareSelect").hidden=order.length<2;
  $("contrast").replaceChildren(...order.map((c,i)=>new Option(name(c),String(i))));
  const display=()=>{
    const c=order[Number($("contrast").value)];
    const a=get(c.first),b=get(c.second),cloned=same(a,b);
    set("checkTitle",cloned?"How much did an identical matchup vary?":"Did "+b.candidate+" improve on "+a.candidate+"?");
    set("checkNote",name(c)+". "+a.pairs.length+" paired starts. "+
      (cloned?"Both entries stayed fixed.":"Only the featured entry changes.")+
      (a.solo?" Each player gets a separate attempt.":"")+
      " Control, handling, passes and slow stops use 30 Hz. Shot and contact counts use 100 Hz.");
    const heading=add(make("tr"),th("Measure"),th(cloned?"First":a.candidate),th(cloned?"Repeat":b.candidate));
    $("checkHead").replaceChildren(heading);
    const score=r=>r.common[0],team=r=>r.teams[0],player=r=>r.players[0];
    const tbody=$("checkRows");
    tbody.replaceChildren();
    const addStat=(label,val)=>{
      const h=make("th","",label);h.scope="row";
      tbody.append(add(make("tr"),h,make("td","",val(a)),make("td","",val(b))));
    };
    addStat(a.solo?"Goals":"Goals for – against",r=>a.solo?r.goals[0]:r.goals.join(" – "));
    addStat("No clear control",r=>pct(score(r).rates.free));
    addStat("Loose outside plays",r=>pct(score(r).rates.unresolved));
    addStat("Team control",r=>pct(score(r).rates.control));
    addStat("Retained handles / moves",r=>ratio(score(r).counts.kept,score(r).counts.moves));
    if(partner(a))addStat("Passes completed",r=>score(r).counts.passes);
    addStat("On target / shots",r=>ratio(team(r).targets,team(r).shots));
    addStat("Edge or high / on target",r=>ratio(team(r).placed,team(r).targets));
    if(!a.solo)addStat("Opposing shots on target",r=>r.teams[1].targets);
    addStat("Forward control",r=>secs(player(r).controlTicks));
    if(a.mode.startsWith("1v1"))addStat("Control at 4+ m/s",r=>secs(player(r).movingTicks));
    addStat("Forward on boards",r=>secs(player(r).wallTicks));
    addStat("Forward slow stops by boards",r=>(r.stops[0].reduce((s,t)=>s+t.frames,0)/30).toFixed(2)+" s");
    $("dual").href=watchBoth(c);
    $("paired").href=url+"/blob/main/progress/"+c.report;
  };
  $("contrast").onchange=display;
  display();
}
const runFor=id=>data.runs.find(r=>r.id===id)||data.runs.find(r=>r.id===data.featured)||data.runs[0];
function select(run){
  active=run;
  reference=active.mode==="5v5"?data.human[active.game]:null;
  const pool=data.windows?.[active.stage];
  windows=reference&&pool&&pool.build===active.game?pool:null;
  labels=[active.candidate,active.opponent];
  $("run").value=active.id;
  showScore();showShots();showMetrics();showPairs();showSource();checkComparison();
}
function lineup(r){
  if(r.mode.endsWith("-g"))return r.mode.slice(0,-2)+" + goalie"+(r.solo?"":"s");
  return r.mode+(r.mode==="5v5"?"":r.solo?" · empty net":" · open nets");
}
function launch(){
  const players=r=>r.candidate+" vs "+r.opponent;
  const ladder=data.runs.filter(r=>r.stage==="ladder");
  const mixed=ladder.some(r=>players(r)!==players(ladder[0]));
  const names=data.runs.map(r=>{
    if(r.stage==="ladder")return lineup(r)+" · "+r.pairs.map(p=>p.kind).join(" / ")+(mixed?" · "+players(r):"");
    const kind={skills:"Six starts",practice:"30 s cap",control:"Repeat"}[r.stage]||title(r.stage);
    return lineup(r)+" · "+kind+" · "+players(r);
  });
  const choices=new Map();
  for(const [i,r] of data.runs.entries()){
    const group=r.stage==="ladder"?"Drill ladder":r.stage==="skills"?"Solo challenges":r.stage==="practice"?"Small teams · six starts":"Paired experiments";
    if(!choices.has(group)){
      const label=make("optgroup"); label.label=group;
      choices.set(group,label);
      $("run").append(label);
    }
    const repeated=names.filter(n=>n===names[i]).length>1;
    choices.get(group).append(new Option(names[i]+(repeated?" · "+r.id:""),r.id));
  }
  for(const a of document.querySelectorAll("[data-match]")){
    a.onclick=event=>{
      if(event.button!==0||event.ctrlKey||event.metaKey||event.altKey||event.shiftKey)return;
      event.preventDefault();
      if(active.id!==a.dataset.match){
        $("run").value=a.dataset.match;
        $("run").onchange();
      }
    };
  }
  const reflect=()=>{
    const id=new URL(location.href).searchParams.get("run"),run=runFor(id);
    set("notice",id&&id!==run.id?"Run "+id.slice(0,48)+" is not published. Showing "+run.id+".":"");
    // Links to a part of this page also land here. Keep the chosen shot.
    if(run!==active)select(run);
  };
  $("run").onchange=()=>{
    select(runFor($("run").value));
    set("notice","");
    const link=new URL(location.href);
    link.searchParams.set("run",active.id);
    link.hash="";
    try{history.pushState(null,"",link)}catch{}
  };
  window.addEventListener("popstate",reflect);
  $("recorded").onclick=()=>{physics=false;showMetrics()};
  $("physical").onclick=()=>{physics=true;showMetrics()};
  $("near").onclick=()=>{similar=true;showMetrics()};
  $("whole").onclick=()=>{similar=false;showMetrics()};
  reflect();$("results").hidden=false;
}
try{launch()}catch(err){
  $("error").hidden=false;
  set("error","Cannot read the run archive. The downloadable tables are linked below.");
  console.error(err);
}
