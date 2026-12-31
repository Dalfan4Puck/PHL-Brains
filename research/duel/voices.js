// Attached only to a comparison of two views of one game.
function bothSeats() {
  for(const id of ['series','role','filter','blind']) $(id).closest('label').hidden=true;
  const host=$('loop').closest('label');
  const mark=(text,loc)=>{
    const b=document.createElement('button');
    b.type='button';b.textContent=text;
    b.onclick=()=>{start(false);move(D.panels[index][loc]/100)};
    b.id=loc+'-freeze';host.before(b);
  };
  mark('Freeze contact','hit');
  mark('Freeze read','decision');
  $('blind').checked=false;
}
function differentEyes(clip,section,side,film,card) {
  const label=(side?'Blue':'Red')+' · '+(side===section.carrier?'starts with puck':'starts defending');
  clip.name=label;
  const values=section.forecast[side].flatMap((z,j)=>Array(film.lengths[j]).fill(j<4?null:z));
  if(values.length!==clip.track.length)throw new Error('Unaligned forecasts');
  let box=card.el.querySelector('.odds');
  if(!box){
    box=document.createElement('div');
    box.className='odds';
    box.innerHTML='<div class="meter"><small>Ours now</small><b></b><i></i></div><div class="meter"><small>Keep rival off</small><b></b><i></i></div><div class="meter"><small>Ours for 0.5 s</small><b></b><i></i></div><div class="advantage"></div>';
    box.title='First is the original skater’s estimate. Forecasts cover 0.86 s from this decision. Half a second can include short gaps. Positive reach means our blade is projected closer. Change is over three decisions.';
    card.el.querySelector('.thought').after(box);
  }
  const info=box.querySelector('.advantage');
  const bars=[...box.querySelectorAll('.meter')];
  const tint=side?'#167499':'#b8404c';
  const signed=n=>(n<0?'−':n>0?'+':'')+(Math.abs(n)/100).toFixed(2);
  box.style.setProperty('--team',tint);
  let last;
  card.odds=i=>{
    const row=values[i];
    if(row===last)return;
    last=row;
    bars.forEach((bar,k)=>{
      const p=row?row[k]/10:0;
      bar.querySelector('b').textContent=row?p.toFixed(1)+'%':'…';
      bar.querySelector('i').style.setProperty('--fill',p+'%');
    });
    info.textContent=row?'Reach '+signed(row[3])+' m   ·   Change '+signed(row[4])+' m in 0.10 s':'Reading the approach…';
  };
}
