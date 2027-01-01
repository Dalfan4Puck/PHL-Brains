// Run with node --test tests/clocks.test.cjs
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {visiblePlan,checkEvents,sparring,separation,pursuitMeter,reliefMeter,wristTurn,quietReach}=require('../research/duel/clocks.js');
test('risk is only meaningful when both estimates support a hold',()=>{
  assert.equal(visiblePlan(-4000,28,99,0),0);
  assert.equal(visiblePlan(-4000,96,43,0),0);
  assert.equal(visiblePlan(-4000,55,51,0),-4000);
  assert.equal(visiblePlan(-4000,54,50,100),-4000);
  assert.equal(visiblePlan(-4100,50,0,300),-4100);
  assert.equal(visiblePlan(-200,10,20,0),-200);
});
test('off-puck corrections distinguish a free reach and a slowed wrist',()=>{
  assert.equal(quietReach(0,0,0,0),null);
  assert.equal(quietReach(800,0,0,0),null);
  const a=quietReach(500,1,3,100);
  assert.equal(a.name,'Settle roll + yaw');
  assert.equal(a.different,true);
  assert.equal(quietReach(200,80,12,0).name,'Free pitch');
  assert.equal(quietReach(200,80,12,0).different,false);
});
test('a three-move wrist and its follow-through have different clocks from a pull',()=>{
 assert.equal(wristTurn(-1100,100,100),null);
 assert.equal(wristTurn(-3100,100,100).name,'Diagonal · 1/3');
 assert.equal(wristTurn(-2500,300,100).name,'Wide sweep · 3/3');
 assert.equal(wristTurn(-2500,400,0).name,'Follow · 1/9');
 assert.equal(wristTurn(-3500,1200,0).different,false);
 assert.equal(wristTurn(-2500,1300,100),null);
});
test('clearance uses the rival blade, its height, and the correct net for both colours',()=>{
 const a=Array(63).fill(0);
 a[43]=300;a[44]=400;a[45]=35000;a[2]=35000;
 assert.equal(reliefMeter(a,1).gap,.5);
 assert.ok(Math.abs(reliefMeter(a,1).depth-5.25924)<1e-7);
 assert.ok(reliefMeter(a,0).depth>75);
 a[2]=a[45]=-35000;
 assert.ok(Math.abs(reliefMeter(a,0).depth-5.25924)<1e-7);
});
test('the puck can pull away even as the skater moves toward it',()=>{
 const a=[3000,0,4000,0,0,0,5000,0,0,0];
 const b=[3060,0,4080,0,0,0,5000,30,0,40];
 assert.deepEqual(pursuitMeter(b,a),{distance:5.05,toward:5});
 assert.deepEqual(pursuitMeter(a,b),{distance:5,toward:-5});
 assert.deepEqual(pursuitMeter(a,null),{distance:5,toward:null});
 assert.equal(pursuitMeter(Array(10).fill(0),b).toward,null);
 const slowed=b.slice();slowed[6]=4800;
 assert.equal(pursuitMeter(slowed,a).toward,4.8);
});
test('a sparring choice can match the original input',()=>{
  assert.equal(sparring(0,0,0,0),null);
  const match=sparring(300,200,0,0);
  assert.equal(match.name,'Stick side · Ctrl');
  assert.equal(match.different,false);
  assert.equal(sparring(0,0,200,100).different,true);
  assert.match(sparring(0,400,300,0).title,/Brake · Pitch/);
});

test('the purple marker follows body motion before crediting the hands',()=>{
  const a=Array(63).fill(0),b=a.slice();
  a[11]=1_000;a[0]=1_000;a[15]=1_000;
  b[10]=-1_000;b[7]=3_000;b[0]=3_000;b[2]=1_000;b[15]=3_000;b[17]=1_000;
  const before=separation(a,b);
  assert.equal(before.body,2);
  assert.equal(before.hand,0);
  assert.equal(before.reach,0);
  assert.deepEqual(before.ghost,[3,1]);
  b[0]+=380;b[15]+=420;
  const after=separation(a,b);
  assert.equal(after.body,2);
  assert.equal(after.hand,0.38);
  assert.equal(after.reach,0.42);
});

function replay(rival, defender, impacts, breaks=[]) {
  const opp=new Array(600).fill(0),hold=opp.slice(),contacts=opp.slice();
  for (const [a,b] of rival)opp.fill(1,a,b);
  for (const [a,b] of defender)hold.fill(1,a,b);
  for (const [a,b] of impacts)contacts.fill(3,a,b);
  return checkEvents({opp,hold,contacts},{breaks},'Blue','Red');
}

test('a contested loss can precede a takeover',()=>{
  const [a]=replay([[0,55]],[[79,195]],[[55,79]],[{tick:55,held:true}]);
  assert.deepEqual([a.t,a.both,a.hold,a.takeaway],[55,24,79,true]);
});

test('recovered possession cuts off both earlier losses',()=>{
  const a=replay([[0,59],[71,96],[138,146]],[[99,133],[160,173],[186,400]],
     [[59,71],[96,99],[146,160]],[{tick:96,held:false},{tick:146,held:true}]);
  assert.deepEqual(a.map(x=>[x.t,x.regained,x.grip,x.hold,x.takeaway]),[
    [59,71,null,null,false],[96,138,99,null,false],[146,null,160,186,true]]);
});

test('a later loose pickup belongs in the viewer without a direct strip',()=>{
  const [m]=replay([[0,193]],[[259,600]],[]);
  assert.equal(m.hold,259);
  assert.equal(m.takeaway,false);
  assert.equal(m.check,false);
});

test('a return for a single tick resets the search',()=>{
  const a=replay([[0,10],[59,60]],[[10,59],[60,110]],[]);
  assert.deepEqual(a.map(x=>x.hold),[null,60]);
  assert.deepEqual(replay([[0,600]],[],[]),[]);
});

test('a split hold denies a rush but is still short of a strip',()=>{
  const [q]=replay([[5,310]],[[310,351],[362,406],[572,600]],[[310,311]],[{tick:310,held:false}]);
  assert.equal(q.takeaway,false);
  assert.equal(q.second.longest,44);
  assert.equal(q.second.ours,85);
  assert.equal(q.second.label,'Split hold, no return');
  assert.deepEqual(q.second.bands.map(b=>b.n),[41,11,44,4]);
});
test('one brief return ends credit, even if the defender controls the rest',()=>{
  const [q]=replay([[0,200],[232,233]],[[200,232],[233,400]],[]);
  assert.equal(q.second.ours,32);
  assert.equal(q.second.after,67);
  assert.equal(q.second.total,99);
  assert.equal(q.regained,232);
  assert.equal(q.reclaimed,233);
  assert.equal(q.second.back,32);
  assert.equal(q.second.bands[1].owner,'Blue');
});
test('a late loss is censored and a full window ends exactly at tick 100',()=>{
  const [a,b]=replay([[0,420],[520,577]],[],[]);
  assert.equal(a.second.back,null);
  assert.equal(a.regained,520);
  assert.equal(a.reclaimed,null);
  assert.equal(a.second.total,0);
  assert.equal(a.second.len,100);
  assert.equal(b.second.len,23);
  assert.match(b.second.label,/Only 0.23 s/);
});
