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
let active,labels,reference,physics=false;
const data=window.PHL_RESULTS;

function film(n=0,time=0){
  return "film/"+active.id+".html?shift="+(n+1)+"&time="+Math.max(0,time-1).toFixed(2);
}
function showScore(){
  const r=active,[a,b]=r.goals;
  set("format",r.mode+"  /  "+r.stage);
  set("sample",r.shifts+(r.solo?" attempts":" shifts")+" · "+r.seconds.toFixed(1)+" s");
  $("teams").replaceChildren(make("span","name a",r.candidate),
    add(make("span","goals"),String(a),make("i","","–"),String(b)),make("span","name b",r.opponent));
  const [w,d,l]=r.wdl;
  set("wdl",r.candidate+" across "+r.pairs.length+(r.pairs.length===1?" start":" starts")+"  ·  "+w+" W   "+d+" D   "+l+" L");
  $("facts").replaceChildren();
  for(const [name,values] of [
    ["Time in control",r.common.map(m=>pct(m.rates.control))],
    ["Retained handles",r.common.map(m=>m.counts.kept)],
    [r.solo?"Shots from 8+ m on target":"Passes completed",r.solo?r.teams.map(x=>x.longTargets):r.common.map(m=>m.counts.passes)],
    ["On target / attempts",r.teams.map(m=>ratio(m.targets,m.shots))]
  ]){
    $("facts").append(add(make("div","fact"),make("b","",values[0]),make("span","",name),make("b","",values[1])));
  }
  $("watch").href=film();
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
    const outcome=e.result==="keeper"?"projected save":e.result==="goal"?"goal":"crossing";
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
  const human=!physics&&reference;
  $("recorded").setAttribute("aria-pressed",String(!physics));
  $("physical").setAttribute("aria-pressed",String(physics));
  const header=add(make("tr"),th("Measure"),th("","plot"),th(labels[0],"a"),th(labels[1],"b"));
  if(human)header.append(th("PHL middle 50%"));
  $("labels").replaceChildren(header);
  $("rows").replaceChildren();
  $("legend").replaceChildren(...labels.map(badge));
  if(physics){
    set("flowHelp","Actual simulation contacts. A keeper interception counts on target only if the incoming path was inside the goal. Forward rows cover the two featured players.");
    const team=active.teams,players=active.players;
    const addRow=(name,source,key,den,fmt=String)=>{
      const values=source.map(t=>den?(t[den]?t[key]/t[den]:null):t[key]);
      const texts=source.map(t=>den?ratio(t[key],t[den]):fmt(t[key]));
      row(name,values,texts,den?1:Math.max(1,...values)*1.07);
    };
    addRow("Team contact control",team,"controlTicks",null,secs);
    if(!active.solo)addRow("Clean transfers",team,"transfers");
    addRow("On target / attempts",team,"targets","shots");
    addRow("Edge or high / on target",team,"placed","targets");
    addRow("High corners",team,"corners");
    addRow("On target from 8+ m",team,"longTargets");
    addRow("On target at keeper contact",team,"keeperTargets");
    addRow("Forward control",players,"controlTicks",null,secs);
    addRow("Forward moving with control",players,"movingTicks",null,secs);
    addRow("Longest forward carry",players,"longestTicks",null,secs);
    addRow("Forward kept after a move",players,"keptMoves","moves");
    if(!active.solo){
      addRow("Forward kept under pressure",players,"keptPressuredMoves","pressuredMoves");
      addRow("Forward turnovers",players,"turnovers");
    }
    addRow("Forward on target",players,"targets","shots");
    addRow("Commands changed",players,"changed","decisions");
  }else{
    const end=human?"Shaded bands cover the middle half of "+human.games+" human "+active.game+" games. Short starts favor different situations.":"Full-strength human ranges are omitted for this format.";
    set("flowHelp","The same motion estimates on both sides. "+end);
    for(const [key,name,percent] of measures){
      if(active.solo&&key==="passesPerMinute")continue;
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
  set("caseHelp","Numbers read "+labels.join(" / ")+". "+(active.solo?"Each skater gets a separate attempt.":"Choose the candidate's color to watch that side of the pair."));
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
    $("pairs").append(add(make("tr"),heading,
      make("td","",p.goals.join(" – ")),
      make("td","",p.controlTicks.map(secs).join(" / ")),
      make("td","",p.handling.map(x=>ratio(...x)).join(" · ")),links));
  }
}
function showSource(){
  const r=active;
  const cmd=r.stage==="ladder"?"ladder":"play";
  const schedule=r.stage==="development"?"dev":r.stage==="public test"?"test":r.stage==="skills"?"skills":null;
  let options=cmd==="ladder"?"":" --format "+r.mode+(schedule?" --set "+schedule:" --starts "+r.pairs.map(x=>x.start).join(" "));
  options+=" --seconds "+r.cap;
  const action="python -m phl_brains match "+cmd+" "+r.entries[0]+" --against "+r.entries[1];
  $("command").textContent=action+options+" --build "+r.game+" --tapes --out local/"+r.id;
  const file=(text,path)=>{
    const a=make("a","",text);
    a.href=url+"/blob/main/"+path;
    return a;
  };
  $("details").replaceChildren(r.date+" · "+r.contributor+" · Puck "+r.game+" · CTU "+r.ctu+" S5. "+
      r.actions.toLocaleString("en-US")+" entrant decisions. "+(cmd==="ladder"?"This runs all ten stages. ":"")+
      "Follow the ",file("local setup guide","SANDBOX.md")," first.",
      ...r.entries.filter(n=>n.endsWith(".json")).flatMap(n=>[" Public brain: ",file(n,n),"."]));
  $("source").href=url+"/commit/"+r.commit;
  $("report").href=url+"/blob/main/progress/runs/"+r.id+".json";
}
const runFor=id=>data.runs.find(r=>r.id===id)||data.runs.find(r=>r.id===data.featured)||data.runs[0];
function select(run){
  active=run;
  reference=active.mode==="5v5"?data.human[active.game]:null;
  labels=[active.candidate,active.opponent];
  $("run").value=active.id;
  showScore();showShots();showMetrics();showPairs();showSource();
}
function launch(){
  const players=r=>r.candidate+" vs "+r.opponent;
  const ladder=data.runs.filter(r=>r.stage==="ladder");
  const mixed=ladder.some(r=>players(r)!==players(ladder[0]));
  const names=data.runs.map(r=>{
    const mode=r.mode.endsWith("-g")?r.mode.slice(0,-2)+" + goalie"+(r.solo?"":"s"):r.mode;
    if(r.stage==="ladder")return mode+" · "+r.pairs.map(p=>p.kind).join(" / ")+(mixed?" · "+players(r):"");
    return mode+" · "+(r.stage==="skills"?"Six starts":title(r.stage))+" · "+players(r);
  });
  const choices=new Map();
  for(const [i,r] of data.runs.entries()){
    const group=r.stage==="ladder"?"Drill ladder":r.stage==="skills"?"Solo challenges":"Paired experiments";
    if(!choices.has(group)){
      const label=make("optgroup"); label.label=group;
      choices.set(group,label);
      $("run").append(label);
    }
    const repeated=names.filter(n=>n===names[i]).length>1;
    choices.get(group).append(new Option(names[i]+(repeated?" · "+r.id:""),r.id));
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
  reflect();$("results").hidden=false;
}
try{launch()}catch(err){
  $("error").hidden=false;
  set("error","Cannot read the run archive. The downloadable tables are linked below.");
  console.error(err);
}
