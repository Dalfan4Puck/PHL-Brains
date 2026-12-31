// Two independent live observations, one recorded shift of randomized practice.
function bothSeats(){
  for(const id of ['series','role','filter','blind']) $(id).closest('label').hidden=true;
  $('blind').checked=false;
  const host=$('loop').closest('label');
  for(const [key,label] of [['decision','Last choice'],['hit','Key moment']]){
    const button=document.createElement('button');
    button.id=key+'-freeze';button.type='button';button.textContent=label;
    button.onclick=()=>{start(false);move(D.panels[index][key]/100)};
    host.before(button);
  }
}
function differentEyes(clip,section,side,movie,card){
  const color=side?'Blue':'Red',starts=side===section.carrier;
  clip.name=color+' · '+(starts?'starts with puck':'starts defending');
  if(!clip.log||clip.log.length!==clip.track.length)throw new Error('Bad policy readout');
  let box=card.el.querySelector('.odds');
  if(!box){
    box=document.createElement('div');box.className='odds';
    for(const label of ['We have it','Loose','They have it']){
      const cell=document.createElement('div');cell.className='meter';
      const title=document.createElement('small');title.textContent=label;
      cell.append(title,document.createElement('b'),document.createElement('i'));
      box.append(cell);
    }
    const info=document.createElement('div');info.className='advantage';box.append(info);
    card.el.querySelector('.thought').after(box);
  }
  box.style.setProperty('--team',side?'#167499':'#b8404c');
  const bars=box.querySelectorAll('.meter');
  const status=box.querySelector('.advantage');
  const at=section.draws[side];
  const interval=movie.lengths.flatMap((n,j)=>Array(n).fill(j));
  clip.labels=at;
  card.odds=t=>{
    const [loose,ours,theirs]=clip.log[t];
    [ours,loose,theirs].forEach((v,j)=>{
      bars[j].querySelector('b').textContent=v+'%';
      bars[j].querySelector('i').style.setProperty('--fill',v+'%');
    });
    const last=at.filter(j=>j<=t).pop();
    const call=last===undefined?'Approach':last===t?'New choice':'Last choice '+(t-last)*10+' ms ago';
    const truth=clip.hold[t]?color:clip.opp[t]?(side?'Red':'Blue'):'Loose';
    status.textContent=call+' · Control after input · '+truth;
    status.title='Observation '+(interval[t]+1)+' of '+movie.lengths.length+' · ownership measured at tick '+t+' on the physics clock.';
  };
}
