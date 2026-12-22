"use strict";
const pred = (r, m) => r["pred_"+m.key];
const wrong = (r, m) => pred(r,m) !== r.label;
const different = r => r.pred_indobert_ft !== r.pred_tfidf_logreg;
function filterRows(rows,models,view,human,q) {
  const checks = {
    all:()=>true, diff:different, bert:r=>wrong(r,models[0]), base:r=>wrong(r,models[1]),
    wrong:r=>models.every(m=>wrong(r,m)), right:r=>models.every(m=>!wrong(r,m))
  };
  const matches = checks[view] || (r=>pred(r,models[Number(view[0])])===view.slice(1));
  return rows.filter(r=>(!human || r.label===human) && matches(r) && r.headline.toLowerCase().includes(q));
}

if (typeof module !== "undefined" && module.exports) module.exports = {filterRows};
if (typeof document !== "undefined") initDashboard();

function initDashboard() {
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const {rows, models, labels, interval, history:epochs} = data;
const [bert, baseline] = models;
const live = Object.values(data.live).some(Boolean);
const title = label => label.charAt(0).toUpperCase() + label.slice(1);
const percent = n => (100*n).toFixed(1) + "%";
const fmt = n => n.toFixed(3);
const date = str => new Date(str.slice(0,10)+"T12:00:00").toLocaleDateString("en-US", {
  month:"short", day:"numeric", year:"numeric"
});
const disagreements = rows.filter(different);
const notes = {
  790459:"The index fell, but the main clause reports foreign investors buying shares. The labeling guide gives the main clause priority, so the human label is positive.",
  778677:"“Boncos” means taking a loss. The headline reports a $30 billion loss, yet IndoBERT predicts positive. The word never appears in the 350 training headlines. This example alone does not establish why the model missed it.",
  785820:"The headline gives an opening exchange rate without saying whether the rupiah strengthened or weakened. The human label is neutral.",
  786663:"The opening words describe pressure on the rupiah. The final words, “sudah lewat,” say the worst has passed. The human label reflects the easing pressure."
};
const featured = [790459,778677,785820,786663].map(id => rows.find(r => r.article_id === id)).filter(Boolean);

// Only fixed labels, computed numbers and local strings enter the HTML templates.
// Scraped headlines and typed text always use textContent or form values.
function tag(label) {
  return labels.includes(label) ? `<span class="tag ${label}">${title(label)}</span>` : "Unavailable";
}
function showChart(metric) {
  const definitions = {
    f1:"F1 balances precision and recall. Higher scores are better.",
    precision:"Of the headlines assigned this label, how many were correct?",
    recall:"Of the headlines with this human label, how many did the model find?"
  };
  const leaders = labels.filter((label,i)=>bert[metric][i]>baseline[metric][i]);
  const summary = leaders.length===2 ?
    "IndoBERT scores higher on "+leaders.join(" and ")+" headlines." : "";
  $("definition").textContent = [summary,definitions[metric]].filter(Boolean).join(" ");
  document.querySelectorAll("[data-metric]").forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.metric === metric));
  const groups = labels.map((label,i) => {
    const bars = models.map((m,j) => {
      const v = m[metric][i];
      return `<div class="bar ${j?"base":""}" style="--score:${100*v}%"
        role="img" aria-label="${m.name} ${label} ${metric} ${fmt(v)}"><b>${fmt(v)}</b></div>`;
    }).join("");
    return `<div class="barset"><span>${title(label)}</span><div class="bars">${bars}</div></div>`;
  });
  const ticks = [0,.25,.5,.75,1].map(n => `<span style="left:${n*100}%">${n}</span>`);
  $("chart").innerHTML = groups.join("") + '<div class="axis">'+ticks.join("")+'</div>';
}

function overview() {
  if (!rows.length) {
    $("source").textContent = "No saved results. Run python -m indofin.evaluate to generate predictions.";
    $("results").hidden = true;
    return;
  }
  const dates = rows.map(r=>r.published).filter(Boolean).sort();
  const range = dates.length ? `<span>·</span>${date(dates[0])} to ${date(dates.at(-1))}` : "";
  $("source").innerHTML = `CNBC Indonesia<span>·</span>${rows.length} hand-labeled test headlines${range}`;
  showChart("f1");
  document.querySelectorAll("[data-metric]").forEach(b => b.onclick = () => showChart(b.dataset.metric));
  $("scoreboard").innerHTML = `<table aria-label="Model scores"><thead><tr>
    <th>Model</th><th>Macro F1</th><th>Accuracy</th></tr></thead><tbody>${models.map((m,i) =>
    `<tr><td><i class="dot ${i?"base":""}"></i>${m.name}</td><td>${fmt(m.macro)}</td>
     <td>${percent(m.correct/rows.length)}</td></tr>`).join("")}</tbody></table>`;
  const gap = Math.abs(bert.correct-baseline.correct);
  const message = gap===1 ? "A one-headline difference in accuracy" :
    `${bert.correct} vs. ${baseline.correct} correct predictions`;
  const uncertainty = interval ? ` The 95% bootstrap interval for the macro F1 difference
    (${fmt(interval[0])} to ${fmt(interval[1])}) ${interval[0]<=0 && interval[1]>=0 ?
      "includes zero, so there’s no clear winner." : "excludes zero."}` : "";
  $("finding").innerHTML = `<h3>${message}</h3><p>${gap===1 ?
    `IndoBERT got ${bert.correct} of ${rows.length} right. The baseline got ${baseline.correct}.` :
    "Each sentiment carries equal weight in macro F1."}${uncertainty}</p>`;
  const sample = [...new Set([...featured.filter(different), ...disagreements])].slice(0,3);
  headlineList("examples",sample);
  $("disagree").textContent = `View all ${disagreements.length} →`;
  $("disagree").onclick = () => openList("diff");
}

let filtered = rows, pageNumber = 1;
const pageSize = 10;
function headlineList(id, items) {
  const root = $(id);
  if (!items.length) {
    root.innerHTML = '<p class="empty">No matching headlines.</p>';
    return;
  }
  const columns = ["Human label", ...models.map(m=>m.name)];
  root.innerHTML = `<div class="headrow heading" aria-hidden="true"><span>Headline</span>
    ${columns.map(c=>`<span>${c}</span>`).join("")}</div>`;
  for (const r of items) {
    const button = document.createElement("button");
    button.className = "headrow";
    const values = [r.label,...models.map(m=>pred(r,m))];
    button.innerHTML = '<span class="story" lang="id"></span>' + values.map((v,i) =>
      `<span><small>${columns[i]}</small>${tag(v)}</span>`).join("") +
      '<span aria-hidden="true" class="chev">›</span>';
    button.querySelector(".story").textContent = r.headline;
    button.setAttribute("aria-label",r.headline+". "+columns.map((c,i)=>c+" "+values[i]).join(", "));
    button.onclick = () => inspect(r);
    root.append(button);
  }
}
function inspect(r) {
  $("date").textContent = "CNBC Indonesia" + (r.published ? "  ·  "+date(r.published) : "");
  $("story").textContent = r.headline;
  $("judgments").innerHTML = `<div><small>Human label</small>${tag(r.label)}</div>` +
    models.map(m=>`<div><small>${m.name}</small>${tag(pred(r,m))}</div>`).join("");
  const hits = models.filter(m=>!wrong(r,m));
  $("reason").textContent = notes[r.article_id] || (hits.length===1 ?
    hits[0].name+" matches the human label." : hits.length ?
    "Both models match the human label." : "Neither model matches the human label.");
  $("retry").hidden = !live && !r.scores;
  $("retry").textContent = live ? "Analyze this headline" : "See saved probabilities";
  $("retry").onclick = () => {
    $("detail").close();
    location.hash = "analyze";
    selectSample(r);
  };
  $("detail").showModal();
}
function renderList() {
  const from = (pageNumber-1)*pageSize;
  const last = Math.ceil(filtered.length/pageSize);
  $("count").textContent = `${filtered.length} of ${rows.length} headlines`;
  $("page").textContent = `Page ${pageNumber} of ${last}`;
  $("back").disabled = pageNumber===1;
  $("next").disabled = pageNumber>=last;
  document.querySelector(".pager").hidden = last<=1;
  headlineList("list",filtered.slice(from,from+pageSize));
  for(const b of document.querySelectorAll(".export"))
    b.disabled = !(b.closest("#overview") ? rows.length : filtered.length);
}
function applyFilters() {
  const q = $("query").value.trim().toLowerCase();
  const view = $("view").value;
  const human = $("sentiment").value;
  filtered = filterRows(rows,models,view,human,q);
  pageNumber = 1;
  renderList();
}
function openList(view, human="") {
  $("query").value = "";
  $("view").value = view;
  $("sentiment").value = human;
  applyFilters();
  location.hash = "headlines";
}
$("clear").onclick = () => openList("all");
$("query").oninput = $("view").onchange = $("sentiment").onchange = applyFilters;
function step(direction) {
  pageNumber += direction;
  renderList();
  $("count").scrollIntoView({block:"start"});
}
$("back").onclick = () => step(-1);
$("next").onclick = () => step(1);

function csvValue(value) {
  const s = String(value ?? "");
  const prefix = /^\s*[=+@-]/.test(s) ? "'" : "";
  return '"'+prefix+s.replaceAll('"','""')+'"';
}
for(const button of document.querySelectorAll(".export")) {
  button.onclick = () => {
    const items = button.closest("#overview") ? rows : filtered;
    if (!items.length) return;
    const fields = Object.keys(items[0]).filter(k=>k!=="scores");
    const lines = items.map(r=>fields.map(k=>csvValue(r[k])).join(","));
    const csv = [fields.join(","),...lines].join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\uFEFF", csv],{type:"text/csv;charset=utf-8"}));
    a.download = "indofin-predictions.csv";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
}

let requestId = 0;
const standby = "Select a headline or enter your own to compare the models.";
function clearOutput() {
  requestId++;
  $("run").disabled = false;
  $("output").innerHTML = `<p>${standby}</p>`;
}
function useSample(r) {
  if (live) {
    $("headline").value = r.headline;
    $("predict").requestSubmit();
  } else {
    if(r.scores) {
      renderScores(r.scores,r);
      return;
    }
    $("output").innerHTML = '<h3 lang="id"></h3>' +
      [...models.map(m=>[m.name,pred(r,m)]),["Human label",r.label]].map(([name,label]) =>
        `<section class="row"><span>${name}</span>${tag(label)}</section>`).join("") +
      '<p class="caption">These are saved test predictions. To score new headlines, train the models with <code>bash run.sh</code> and restart the app.</p>';
    $("output").querySelector("h3").textContent = r.headline;
  }
}
function selectSample(r) {
  useSample(r);
  if(window.matchMedia("(max-width:820px)").matches)
    requestAnimationFrame(()=>$("mode").scrollIntoView({block:"start"}));
}
function analyzeSetup() {
  const examples = [...new Set([...featured,...rows])].slice(0,5);
  for(const r of examples) {
    const b = document.createElement("button");
    b.textContent = r.headline;
    b.lang = "id";
    b.onclick = () => selectSample(r);
    $("samples").append(b);
  }
  $("sample-heading").hidden = !examples.length;
  $("predict").hidden = !live;
  if (!live) {
    $("mode").textContent = "Saved predictions";
    document.querySelector('nav a[href="#analyze"]').textContent = "Examples";
    $("sample-heading").textContent = "Select a test headline";
    document.querySelector("#analyze h1").textContent = "Explore saved predictions";
    document.querySelector("#analyze .intro p").textContent =
      "This report uses held-out headlines. Run the local app to score new text.";
    if(examples.length) useSample(examples[0]);
    else $("output").textContent = "Run bash run.sh and restart the app to enable analysis.";
  } else {
    clearOutput();
    $("headline").placeholder = "Enter a headline or choose an example below";
  }
}
$("headline").oninput = clearOutput;
$("erase").onclick = () => {
  $("headline").value = "";
  clearOutput();
  $("headline").focus();
};
function renderScores(scores,match) {
    $("output").innerHTML = (live?"":'<p lang="id" id="saved-text"></p>')+Object.entries(data.names).map(([key,name]) => {
      const prob = scores[key];
      if(!prob) return `<section>${name} is unavailable.</section>`;
      const winner = labels.reduce((a,b)=>prob[a]>=prob[b]?a:b);
      return `<section><div class="row"><h3>${name}</h3>${tag(winner)}</div>`+
        labels.map(label=>`<div class="prob"><span>${title(label)}</span>
        <div class="track"><i class="${label}" style="--score:${percent(prob[label])}"></i></div>
        <span>${percent(prob[label])}</span></div>`).join("")+"</section>";
    }).join("") + (match?`<div class="row">Human label ${tag(match.label)}</div>`:"")+
      '<p class="caption">Bars show model probabilities for each label. Only the headline text is scored.</p>';
    if(!live) $("saved-text").textContent = match.headline;
}
$("predict").onsubmit = async e => {
  e.preventDefault();
  const text = $("headline").value.trim();
  if(!text) {
    $("output").textContent = "Enter a headline first.";
    return;
  }
  const id = ++requestId;
  $("run").disabled = true;
  $("output").textContent = "Scoring headline… The first run loads the models.";
  try {
    const res = await fetch("/analyze", {method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({text})});
    if(!res.ok) throw new Error("Inference unavailable");
    const scores = await res.json();
    if(id!==requestId) return;
    const match = rows.find(r => r.headline===text);
    renderScores(scores,match);
  } catch {
    if(id===requestId) $("output").textContent = "Analysis failed. Check the local server and model files, then try again.";
  } finally {
    if(id===requestId) $("run").disabled = false;
  }
};

function matrix(m,i) {
  const panel = document.createElement("div");
  panel.innerHTML = `<h3>${m.name}</h3><table class="matrix" aria-label="${m.name} confusion matrix">
    <thead><tr><th>Actual</th>${labels.map(l=>`<th>${title(l)}</th>`).join("")}</tr></thead>
    <tbody>${m.matrix.map((line,y)=>`<tr><th scope="row">${title(labels[y])}</th>`+
      line.map((count,x)=>{
        const share = count/(line.reduce((a,b)=>a+b)||1);
        return `<td><button data-x="${x}" data-y="${y}" aria-label="${labels[y]} predicted as ${labels[x]}, ${count} headlines"
          style="background:rgba(170,13,35,${.04+.96*share});color:${share>.52?"white":"#191919"}">${count}</button></td>`;
      }).join("")+"</tr>").join("")}</tbody></table>`;
  for (const label of labels) {
    $("view").add(new Option(`${m.name} predicts ${label}`,i+label));
  }
  for (const b of panel.querySelectorAll("button")) {
    b.onclick = () => openList(i+labels[b.dataset.x],labels[b.dataset.y]);
  }
  $("matrices").append(panel);
}
function curve(name, keys, max) {
  const colors = ["#bd0c26","#80838a"];
  const x = i => 44+362*i/Math.max(epochs.length-1,1);
  const y = v => 166-144*v/max;
  const lines = [0,.25,.5,.75,1].map(t=>`<path d="M44 ${y(t*max)}H406" stroke="#dfe5ed"/>
    <text x="36" y="${y(t*max)+4}" text-anchor="end">${+(t*max).toFixed(2)}</text>`).join("");
  const ticks = epochs.map((r,i)=>`<text x="${x(i)}" y="187" text-anchor="middle">${r.epoch}</text>`).join("");
  const plots = keys.map((key,j)=>`<g fill="${colors[j]}"><polyline fill="none" stroke="${colors[j]}"
    stroke-width="2.5" points="${epochs.map((r,i)=>x(i)+","+y(r[key])).join(" ")}"/>
    ${epochs.map((r,i)=>`<circle cx="${x(i)}" cy="${y(r[key])}" r="4"><title>Epoch ${r.epoch}, ${fmt(r[key])}</title></circle>`).join("")}</g>`).join("");
  return `<div><h3>${name}</h3><svg viewBox="0 0 430 210" role="img" aria-label="${name} by epoch">
    ${lines+ticks+plots}<text x="220" y="207" text-anchor="middle">Epoch</text></svg>
    <div class="legend"><span>${keys.length===2?"Training":"Validation"}</span>${keys.length===2?"<span>Validation</span>":""}</div></div>`;
}
function method() {
  $("splits").textContent = "The data come from CNBC Indonesia’s Market section. "+
    (data.sizes.train && data.sizes.val ? `Claude labeled ${data.sizes.train} training and ${data.sizes.val} validation headlines. ` : "")+
    `The author labeled ${rows.length} held-out headlines from an investor’s perspective without seeing the AI labels.`;
  if (rows.length && rows.every(r=>r.ai_label)) {
    const same = rows.filter(r=>r.label===r.ai_label).length;
    $("agreement").textContent = `The AI and human labels agree on ${same} of ${rows.length} test headlines. Only the human labels determine the reported test scores.`;
  }
  $("errors").hidden = !rows.length;
  models.forEach(matrix);
  $("training").hidden = !epochs?.length;
  if(epochs?.length) {
    const best = epochs.reduce((a,b)=>a.val_macro_f1>=b.val_macro_f1?a:b);
    const low = epochs.reduce((a,b)=>a.val_loss<=b.val_loss?a:b);
    $("checkpoint").textContent = `Validation loss was lowest at epoch ${low.epoch}. The selected checkpoint, epoch ${best.epoch}, had the highest validation macro F1 (${fmt(best.val_macro_f1)}).`;
    const limit = Math.ceil(Math.max(...epochs.flatMap(e=>[e.train_loss,e.val_loss]))*5)/5;
    $("curves").innerHTML = curve("Cross-entropy loss",["train_loss","val_loss"],limit) +
      curve("Validation macro F1",["val_macro_f1"],1);
  }
}

const monitor = data.archive ? setupBrief(data.archive) : null;
for (const selector of ['nav a[href="#brief"]', 'nav a[href="#banks"]', '#monitor-method']) {
  document.querySelector(selector).hidden = !monitor;
}
$("print").onclick = () => window.print();
function navigate() {
  const screens = [...document.querySelectorAll(".screen")];
  const banks = location.hash==="#banks";
  const current = screens.find(el => el.id!=="brief" && "#"+el.id===location.hash)
    || (monitor ? $("brief") : $("overview"));
  const inBrief = current.id==="brief";
  $("issue").hidden = !inBrief;
  const active = banks && inBrief ? "#banks" : "#"+current.id;
  screens.forEach(el=>el.hidden = el!==current);
  for (const a of document.querySelectorAll("nav a")) {
    if(a.hash===active) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  if(inBrief) monitor(banks);
  window.scrollTo(0,0);
}
overview();
method();
applyFilters();
analyzeSetup();
window.addEventListener("hashchange",navigate);
navigate();
}
