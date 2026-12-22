const test = require("node:test");
const assert = require("node:assert/strict");
const {editionStats, shiftDay} = require("../src/indofin/web/brief.js");

function sample() {
  const archive={topics:["Credit"],banks:["BRI"],days:{}};
  // The morning edition must exclude its own day as well as all future news.
  for(let i=0;i<=35;i++) {
    const day=shiftDay("2026-01-01",-i);
    const matches=i===0?10:i===1?3:1;
    archive.days[day]=Array.from({length:10},(_,j)=>({
      tags:j<matches?["Credit","BRI"]:[], bert:j<2?"negative":"neutral", baseline:"neutral"
    }));
  }
  return archive;
}
test("Daily alert uses a separate 28-day baseline across year boundaries",()=>{
  const [s]=editionStats(sample(),"2026-01-01",false);
  assert.equal(s.now.count,3);
  assert.equal(s.before.share,.1);
  assert.equal(s.before.total,280);
  assert.equal(s.points.at(-1).day,"2025-12-31");
  assert.equal(s.alert,true);
  assert.equal(s.now.other,0);
});
test("Bank week and prior period do not overlap",()=>{
  const [s]=editionStats(sample(),"2026-01-01",true);
  assert.equal(s.now.count,9);
  assert.equal(s.before.count,28);
  assert.equal(s.alert,false);
});
test("Require two negative labels and three titles, including after zero prior coverage",()=>{
  const a=sample();
  for (const [d,rows] of Object.entries(a.days)) {
    if(d<"2025-12-31") rows.forEach(r=>r.tags=[]);
  }
  const alert=()=>editionStats(a,"2026-01-01",false)[0].alert;
  assert.equal(alert(),true);
  const last=a.days["2025-12-31"];
  last[0].bert=null;
  assert.equal(alert(),false);
  last[0].bert="negative";
  last[2].tags=[];
  assert.equal(alert(),false);
});

