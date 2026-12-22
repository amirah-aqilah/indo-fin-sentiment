"use strict";
function predict(text,data,baseline=false){
 text=text.toLowerCase().replace(/\b(?:bank indonesia|central bank)\b/g,"bi");
 const w=data.weights, counts=new Map(), words=text.toLowerCase().match(/[a-z]+/g)||[];
 function add(s){counts.set(s,(counts.get(s)||0)+1)}
 for(const [key,pattern] of Object.entries(data.families)){
  if(new RegExp("\\b(?:"+pattern+")\\b","i").test(text))counts.set("@"+key,10);
 }
 for(const word of words){
  add(word);const chars="^"+word+"$";
  for(let j=0;j<=chars.length-4;j++)add("#"+chars.slice(j,j+4));
 }
 const x=data.vocab.map((s,i)=>counts.has(s)?(1+Math.log(counts.get(s)))*data.idf[i]:0);
 const norm=Math.sqrt(x.reduce((a,b)=>a+b*b,0));
 if(!norm)return null;
 function layer(key,v){
  return w[key+".weight"].map((row,i)=>row.reduce((sum,b,j)=>sum+b*v[j],w[key+".bias"][i]));
 }
 if(baseline)return ["sector","risk"].map(k=>{
  const m=data.linear[k];
  const scores=m.weights.map((row,i)=>row.reduce((sum,b,j)=>sum+b*x[j]/norm,m.bias[i]));
  return data.classes[k][scores.indexOf(Math.max(...scores))];
 });
 const relu=x=>Math.max(0,x);
 const f=layer("layers.3",layer("layers.0",x.map(n=>n/norm)).map(relu)).map(relu);
 return ["sector","risk"].map((k,j)=>{
  const scores=layer("heads."+j,f);
  return data.classes[k][scores.indexOf(Math.max(...scores))];
 });
}
function parseLabels(csv,rows,classes){
 const [header,...lines]=csv.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
 if(header!=="article_id,sector,risk"||!lines.length)throw Error("Choose a CSV saved by the blind labeling form.");
 const valid=new Set(rows.filter(r=>r.position>=0).map(r=>r.id)), result={};
 for(const line of lines){
  const [id,sector,risk,extra]=line.split(",");
  if(!valid.has(id)||result[id]||extra!==undefined||!classes.sector.includes(sector)||!classes.risk.includes(risk))
   throw Error("Invalid or repeated label. Check the exported file.");
  result[id]={sector,risk};
 }
 return result;
}
function score(rows,labels,base=false){
 const correct=(r,key)=>r[key+(base?"BasePred":"Pred")]===labels[r.id][key];
 return [rows.filter(r=>correct(r,"sector")).length,rows.filter(r=>correct(r,"risk")).length,
 rows.filter(r=>correct(r,"sector")&&correct(r,"risk")).length];
}
if(typeof module!=="undefined")module.exports={predict,parseLabels,score};
if(typeof document!=="undefined")start();
function start(){
 const $=id=>document.getElementById(id), data=JSON.parse($("data").textContent),{rows,classes}=data;
 const pct=n=>(n*100).toFixed(1)+"%";
 const make=(type,text,cls="")=>{const el=document.createElement(type);el.textContent=text;el.className=cls;return el};
 const day=r=>new Date(r.date+"T12:00:00").toLocaleDateString("en-GB",{month:"short",day:"numeric"});
 const reference=Object.fromEntries(rows.filter(r=>r.position>=0).map(r=>[r.id,{sector:r.tagsector,risk:r.tagrisk}]));
 let reviews={},labels={...reference},manual=false,page=0,filtered=[],onlyFlags=false,recent=false,screen="",current;
 try{reviews=JSON.parse(localStorage.getItem("indofin-reviews-v2")||"{}")}catch{}
 const tag=(r,k)=>reviews[r.id]?.[k]||labels[r.id]?.[k]||r["tag"+k];
 const recentRow=r=>r.date>="2026-11-16"&&r.date<="2026-12-15";
 const topics=[...new Set(rows.map(r=>r.topic))].sort();
 function options(id,items,title){
  if(title)$(id).add(new Option(title,""));
  items.forEach(x=>$(id).add(new Option(x,x)));
 }
 options("s",classes.sector,"All sectors");options("t",topics,"All topics");options("r",classes.risk,"All risks");
 options("origin",["ANTARA","CNBC Indonesia"],"Both sources");
 options("errors",["Sector errors","Risk errors","Both correct","Unlabeled"],"All test cases");
 options("editS",classes.sector);options("editR",classes.risk);
 function table(head,lines){
  const t=make("table","");
  for(const [i,line] of [head,...lines].entries()){
   const row=t.insertRow();for(const value of line)row.append(make(i?"td":"th",value));
  }return t;
 }
 $("dev").append(table(["Task","Neural accuracy","LR accuracy","Neural macro F1","LR macro F1"],["sector","risk"].map(k=>{
 const a=data.metrics[k],b=data.metrics[k+"Base"];return [k,pct(a.acc),pct(b.acc),a.macro.toFixed(3),b.macro.toFixed(3)];
 })));
 function evaluate(){
  const root=$("human");root.replaceChildren();
  const labeled=rows.filter(r=>labels[r.id]);
  if(!labeled.length)return;
  root.append(make("p",manual?"Scoring imported labels only. Reload to return to the AI comparison.":"AI reference labels · The random sample is the better estimate for this collection."));
  for(const [name,part] of [["All reviewed cases",labeled],["Random sample",labeled.filter(r=>r.position<50)],["Extra risk cases",labeled.filter(r=>r.position>=50)]]){
   if(!part.length)continue;
   const result=base=>[base?"Logistic regression":"Neural network",...score(part,labels,base).map(n=>n+"/"+part.length+" ("+pct(n/part.length)+")")];
   root.append(make("h3",name+" · "+part.length+" of "+(part===labeled?100:50)+" reviewed"),table(["Model","Sector","Risk","Both correct"],[result(false),result(true)]));
   const detail=make("details","");detail.append(make("summary","Which risks did the neural model miss?"));
   detail.append(table(["Risk","Human labels","Found","False alarms"],classes.risk.map(k=>{
    const actual=part.filter(r=>labels[r.id].risk===k),hit=actual.filter(r=>r.riskPred===k).length;
    return [k,actual.length,hit,part.filter(r=>r.riskPred===k).length-hit];
   })));root.append(detail);
  }
 }
 $("importer").onclick=()=>$("file").click();
 $("file").onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{
   const added=parseLabels(await f.text(),rows,classes);
   if(!manual){labels={};manual=true}
   Object.assign(labels,added);
   $("notice").textContent=Object.keys(labels).length+" human labels loaded in this session. Reimport after reopening.";
   evaluate();reset();render();
  }catch(err){$("notice").textContent=err.message}
  e.target.value="";
 };
 $("try").onsubmit=e=>{
  e.preventDefault();const result=predict($("title").value,data);
  const base=predict($("title").value,data,true);
  $("prediction").replaceChildren();
  if(!result){$("prediction").textContent="No matching vocabulary. Try a more specific headline.";return}
  $("prediction").append(table(["Model","Sector","Risk"],[["Neural network",...result],["Logistic regression",...base]]));
  if(result.join()!==base.join())$("prediction").append(make("p","The models disagree. Check the sector and risk before flagging."));
 };
 const monthly=Array.from({length:12},(_,i)=>rows.filter(r=>+r.date.slice(5,7)===i+1&&/MSCI/i.test(r.headline)).length);
 monthly.forEach((n,i)=>{
  const div=make("div","",n===Math.max(...monthly)?"peak":"");
  div.style.height=(n/Math.max(...monthly)*80)+"%";
  div.append(make("b",n),make("span","Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ")[i]));
  $("trend").append(div);
 });
 function summarize(){
  const counts={};
  for(const r of rows.filter(recentRow)){
   const risk=tag(r,"risk");if(risk==="No clear risk")continue;
   const k=tag(r,"sector")+"|"+risk;counts[k]=(counts[k]||0)+1;
  }
  $("watch").replaceChildren();
  Object.entries(counts).sort((a,b)=>b[1]-a[1]).slice(0,5).forEach(([key,n])=>{
   const [sector,risk]=key.split("|"),b=make("button","","pair"),s=make("span",sector);
   s.append(make("small",risk+" risk"));b.append(s,make("b",n+" →"));
   b.onclick=()=>{reset();recent=true;$("s").value=sector;$("r").value=risk;showList()};$("watch").append(b);
  });
 }
 function bars(k){
  const root=$(k+"Bars"),sel=k==="sector"?$("s"):$("t");
  const count=(k==="sector"?classes.sector:topics).map(name=>[name,rows.filter(r=>(k==="sector"?tag(r,k):r.topic)===name).length]).sort((a,b)=>b[1]-a[1]);
  root.replaceChildren();
  count.forEach(([name,n])=>{
   const b=make("button","","bars"+(sel.value===name?" active":"")),bar=make("i",""),v=make("em","");
   v.style.width=n/count[0][1]*100+"%";bar.append(v);b.append(make("span",name),bar,make("b",n));
   b.onclick=()=>{sel.value=sel.value===name?"":name;showList()};root.append(b);
  });
 }
 function reset(){for(const id of ["s","t","r","origin","errors","q"])$(id).value="";recent=onlyFlags=false;page=0}
 function showList(){page=0;render();$("ledger").scrollIntoView()}
 $("msci").onclick=()=>{reset();$("q").value="MSCI";showList()};
 const prompts={Credit:"Check loan quality, overdue balances and provisions against the latest filing.",Liquidity:"Compare deposit flows, liquid assets and upcoming funding needs.",Market:"Verify the reference price and identify the exposure to rates, currencies or stocks.",Operational:"Check incident dates, service disruption and reported losses.",Compliance:"Verify the rule, effective date and enforcement status with the regulator.",Strategic:"Check transaction terms, implementation dates and the effect on the business model.","No clear risk":"Record any missing information before assigning a risk."};
 $("editR").onchange=()=>$("action").textContent=prompts[$("editR").value];
 function inspect(r){
  current=r;$("story").textContent=r.headline;$("info").textContent=r.source+" · "+r.date+" · "+r.topic;
  $("original").textContent=r.original;$("source").href=r.url;
  $("models").textContent="Neural network · "+r.sectorPred+" / "+r.riskPred+". Logistic regression · "+r.sectorBasePred+" / "+r.riskBasePred+".";
  $("editS").value=tag(r,"sector");$("editR").value=tag(r,"risk");$("editR").onchange();
  $("note").value=reviews[r.id]?.note||"";$("flag").checked=!!reviews[r.id]?.flag;
  $("undo").hidden=!reviews[r.id];$("detail").showModal()
 }
 function persist(){try{localStorage.setItem("indofin-reviews-v2",JSON.stringify(reviews))}catch{alert("Reviews are in memory only. Export before closing.")}render()}
 $("apply").onclick=()=>{reviews[current.id]={sector:$("editS").value,risk:$("editR").value,note:$("note").value,flag:$("flag").checked};persist();$("detail").close()};
 $("undo").onclick=()=>{delete reviews[current.id];persist();$("detail").close()};
 $("close").onclick=()=>$("detail").close();
 function match(r){
  const gold=labels[r.id],err=$("errors").value;
  if(screen==="test"){
   if(r.position<0)return false;
   if(err==="Unlabeled"&&gold)return false;
   if(err==="Sector errors"&&(!gold||gold.sector===r.sectorPred))return false;
   if(err==="Risk errors"&&(!gold||gold.risk===r.riskPred))return false;
   if(err==="Both correct"&&(!gold||gold.sector!==r.sectorPred||gold.risk!==r.riskPred))return false;
  }
  return (!recent||recentRow(r))&&(!onlyFlags||reviews[r.id]?.flag)&&
   (!$("s").value||tag(r,"sector")===$("s").value)&&(!$("r").value||tag(r,"risk")===$("r").value)&&
   (!$("t").value||r.topic===$("t").value)&&(!$("origin").value||r.source===$("origin").value)&&
   (r.headline+" "+r.original).toLowerCase().includes($("q").value.trim().toLowerCase());
 }
 function render(){
  const test=screen==="test";
  $("heading").textContent=test?"Held-out headlines":"News archive";
  $("errors").hidden=!test;$("origin").hidden=test;
  if(screen==="highlights")summarize();
  if(screen==="sector"||screen==="topics")bars(screen==="sector"?"sector":"topic");
  filtered=rows.filter(match);if(test)filtered.sort((a,b)=>a.position-b.position);
  const total=Math.ceil(filtered.length/12);page=Math.max(0,Math.min(total-1,page));
  $("flags").textContent="Flagged ("+rows.filter(r=>reviews[r.id]?.flag&&(!test||r.position>=0)).length+")";
  $("flags").classList.toggle("active",onlyFlags);
  $("count").textContent=filtered.length+" of "+(test?100:rows.length)+" headlines"+(recent?" · Nov 16 to Dec 15":"")+(test?" · Error filters apply to the neural network.":" · Select a title to review it or use ⚑ to flag it.");
  const list=$("list");list.replaceChildren();
  const head=make("div","","record labels");
  ["Date","Headline","Sector","Topic","Risk","Flag"].forEach(x=>head.append(make("span",x)));list.append(head);
  if(!filtered.length)list.append(make("p","No matches. Reset the filters or import your labels."));
  filtered.slice(page*12,page*12+12).forEach(r=>{
   const row=make("div","","record"),b=make("button",r.headline,"headline");
   b.onclick=()=>inspect(r);const gold=labels[r.id];
   let info=r.original?"CNBC Indonesia · Translated":"ANTARA · English";
   if(test)info+=" · #"+(r.position+1)+" · Neural model: "+r.sectorPred+" / "+r.riskPred+(gold?(manual?" · Your labels: ":" · AI reference: ")+gold.sector+" / "+gold.risk:"");
   if(reviews[r.id])info+=" · Reviewed";
   b.append(make("small",info));row.append(make("time",day(r)),b);
   for(const [key,value] of [["Sector",tag(r,"sector")],["Topic",r.topic],["Risk",tag(r,"risk")]]){
    const el=make("span","");el.append(make("small",key),value);row.append(el);
   }
   const f=make("button","⚑","tag"+(reviews[r.id]?.flag?" active":""));f.setAttribute("aria-label","Flag "+r.headline);f.setAttribute("aria-pressed",!!reviews[r.id]?.flag);
   f.onclick=()=>{const prev=reviews[r.id]||{};reviews[r.id]={...prev,flag:!prev.flag};if(!reviews[r.id].flag&&!prev.sector)delete reviews[r.id];persist()};
   row.append(f);list.append(row);
  });
  $("prev").disabled=page===0;$("next").disabled=page>=total-1;$("pager").hidden=total<=1;
  $("pages").textContent="Page "+(page+1)+" of "+total;$("export").disabled=!filtered.length;
 }
 $("q").oninput=()=>{page=0;render()};
 for(const id of ["s","t","r","origin","errors"])$(id).onchange=()=>{page=0;render()};
 $("clear").onclick=()=>{reset();render()};
 $("flags").onclick=()=>{const next=!onlyFlags;reset();onlyFlags=next;render()};
 for(const id of ["prev","next"])$(id).onclick=()=>{page+=id==="prev"?-1:1;render();$("ledger").scrollIntoView()};
 $("export").onclick=()=>{
  const csv=v=>'"'+String(v??"").replace(/^\s*[=+@-]/,"'$&").replaceAll('"','""')+'"';
  const lines=filtered.map(r=>[r.id,r.date,r.source,r.headline,r.original,tag(r,"sector"),r.topic,tag(r,"risk"),r.sectorPred,r.riskPred,r.sectorBasePred,r.riskBasePred,labels[r.id]?.sector,labels[r.id]?.risk,!!reviews[r.id]?.flag,reviews[r.id]?.note,r.url].map(csv).join(","));
  lines.unshift("article_id,date,source,headline,original,sector,topic,risk,neural_sector,neural_risk,lr_sector,lr_risk,"+(manual?"human_sector,human_risk":"ai_sector,ai_risk")+",flagged,note,url");
  const a=make("a","");a.download="IndoFin_review.csv";a.href=URL.createObjectURL(new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
 };
 function nav(){
  const pages=["highlights","sector","topics","test"];screen=pages.includes(location.hash.slice(1))?location.hash.slice(1):pages[0];
  for(const id of pages)$(id).hidden=screen!==id;
  document.querySelectorAll("nav a").forEach(a=>{if(a.hash==="#"+screen)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")});
  reset();render();window.scrollTo(0,0);
 }
 evaluate();window.addEventListener("hashchange",nav);nav();
}
