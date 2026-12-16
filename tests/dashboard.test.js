// Run with node --test tests/dashboard.test.js. No package install needed.
const test = require("node:test");
const assert = require("node:assert/strict");
const {filterRows} = require("../src/indofin/web/dashboard.js");
const models = [{key:"indobert_ft"},{key:"tfidf_logreg"}];
const rows = [
  ["IHSG naik", "positive", "neutral", "neutral"],
  ["Rupiah Rp16.500", "negative", "negative", "positive"],
  ["OJK", "neutral", "neutral", "neutral"]
].map(([headline,label,pred_indobert_ft,pred_tfidf_logreg]) =>
  ({headline,label,pred_indobert_ft,pred_tfidf_logreg}));
const select = (view, label="", query="") => filterRows(rows,models,view,label,query);

test("Error and agreement filters", () => {
  assert.deepEqual(["all","bert","base","diff","wrong","right"].map(v => select(v).length),
    [3,1,2,1,1,1]);
});
test("Literal search and combined filters", () => {
  assert.deepEqual(select("diff","","rp16."),[rows[1]]);
  assert.equal(select("all","","." ).length,1);
  assert.deepEqual(select("wrong","positive","ihsg"),[rows[0]]);
  assert.deepEqual(select("wrong","positive","ojk"),[]);
});
test("Matrix cells select the actual and predicted labels in the right order", () => {
  assert.deepEqual(select("0neutral","positive"),[rows[0]]);
  assert.deepEqual(select("1positive","negative"),[rows[1]]);
  assert.deepEqual(select("0positive","negative"),[]);
});
