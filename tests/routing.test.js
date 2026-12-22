const test=require('node:test');
const assert=require('node:assert/strict');
const {score,parseLabels,predict}=require('../src/indofin/web/edition.js');
const data=require("../results/routing.json");
const held=data.rows.filter(r=>r.position>=0);
test("English collection and blind split",()=>{
 assert.equal(new Set(data.rows.map(r=>r.url)).size,643);
 assert.equal(held.length,100);
 assert(held.every(r=>r.source==="ANTARA"));
 assert.equal(data.rows.filter(r=>r.original).length,100);
});
test("Portable inference reproduces all held-out Python outputs",()=>{
 for(const r of held){
  assert.deepEqual(predict(r.headline,data),[r.sectorPred,r.riskPred]);
  assert.deepEqual(predict(r.headline,data,true),[r.sectorBasePred,r.riskBasePred]);
 }
});
test("Imported references must match held-out IDs, unique rows and allowed labels",()=>{
 const h="article_id,sector,risk\n",row=held[0],line=row.id+","+row.sectorPred+","+row.riskPred;
 const load=csv=>parseLabels(h+csv,data.rows,data.classes);
 assert.deepEqual(score([row],load(line)),[1,1,1]);
 assert.throws(()=>load(line+"\n"+line));
 assert.throws(()=>load("unknown,Banking,Credit"));
 assert.throws(()=>load(row.id+",Banking,abc"));
});

