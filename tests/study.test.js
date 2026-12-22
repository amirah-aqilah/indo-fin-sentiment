const test=require("node:test");
const assert=require("node:assert/strict");
const {parseLabels,grade}=require("../src/indofin/web/study.js");
const sectors=["Banking","Public finance"],risks=["Liquidity","Credit"];
const rows=[{id:"19",split:"test"},{id:"40",split:"test"},{id:"21",split:"train"}];
const csv="article_id,sector,risk\r\n19,Banking,Credit|Liquidity\r\n40,Public finance,No clear risk";
test("Review form preserves sets and rejects duplicate or training IDs",()=>{
 const a=parseLabels(csv,rows,sectors,risks);
 assert.deepEqual(a["40"].risks,[]);
 assert.deepEqual(a["19"].risks,["Credit","Liquidity"]);
 for(const invalid of ["21,Banking,Credit","40,Banking,Credit","22,Banking,Credit"])
  assert.throws(()=>parseLabels(csv+"\n"+invalid,rows,sectors,risks));
});
test("Risk matrix order, false positives, omissions and exact sets",()=>{
 const a=parseLabels(csv,rows,sectors,risks);
 const results={model:{predictions:{"19":["Banking",["Liquidity"]],"40":["Banking",["Credit"]]}}};
 const g=grade(rows.slice(0,2),a,results,"model",sectors,risks);
 assert.deepEqual(g.bin,[[1,0,0,1],[0,1,1,0]]);
 assert.deepEqual(g.cm,[[1,0],[1,0]]);
 assert.equal(g.risk[2],.5);
 assert.equal(g.exact,0);
});
