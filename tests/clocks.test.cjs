// Run with node --test tests/clocks.test.cjs
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {checkEvents}=require('../research/duel/clocks.js');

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
