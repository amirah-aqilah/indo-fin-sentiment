"use strict";
const same=(a,b)=>a.length===b.length&&a.every(k=>b.includes(k));
const display=a=>a.join(", ")||"No clear risk";
function grade(items,refs,results,name,sectors,risks){
 const cm=sectors.map(()=>sectors.map(()=>0)),bin=risks.map(()=>[0,0,0,0]);
 let exact=0,accuracy=0,joint=0;
 for(const r of items){
  const y=refs[r.id],[s,z]=results[name].predictions[r.id];
  cm[sectors.indexOf(y.sector)][sectors.indexOf(s)]++;
  risks.forEach((k,i)=>bin[i][(y.risks.includes(k)?0:1)+(z.includes(k)?0:2)]++);
  accuracy+=s===y.sector;exact+=same(y.risks,z);joint+=s===y.sector&&same(y.risks,z);
 }
 function metrics(counts){
  const sums=[0,0,0];
  for(const [tp,fp,fn] of counts){
   sums[0]+=tp/(tp+fp||1);sums[1]+=tp/(tp+fn||1);sums[2]+=2*tp/(2*tp+fp+fn||1);
  }
  return sums.map(n=>n/counts.length);
 }
 const sum=a=>a.reduce((s,v)=>s+v,0);
 return {cm,bin,sector:metrics(cm.map((row,i)=>[row[i],sum(cm.map(r=>r[i]))-row[i],sum(row)-row[i]])),
         risk:metrics(bin),accuracy,exact,joint};
}
function parseLabels(text,items,sectors,risks){
 const [header,...lines]=text.trim().split(/\r?\n/), out={};
 if(header!=="article_id,sector,risk"||!lines.length)throw Error("Choose a CSV from the multilabel review form.");
 for(const line of lines){
  const [id,sector,list,extra]=line.split(","),rs=list==="No clear risk"?[]:(list||"").split("|");
  if(!items.some(r=>r.id===id&&r.split==="test")||out[id]||!sectors.includes(sector)||extra!==undefined||rs.some(k=>!risks.includes(k))||new Set(rs).size!==rs.length)
   throw Error("Unknown article, duplicate or invalid label.");
  out[id]={sector,risks:rs};
 }
 return out;
}
if(typeof module!=="undefined")module.exports={grade,parseLabels};
if(typeof document!=="undefined")init();
function init(){
 const $=id=>document.getElementById(id);
 const {rows,sectors,risks,results,offline}=JSON.parse($("data").textContent);
 const names=Object.keys(results), test=rows.filter(r=>r.split==="test").sort((a,b)=>a.position-b.position);
 const ai=Object.fromEntries(test.map(r=>[r.id,r])), make=(tag,text="",cls="")=>{const el=document.createElement(tag);el.className=cls;el.textContent=text;return el};
 let refs=ai,screen="",page=0,filtered=[],flagged=false,recent=false,selected=null,edits={},cell=null,cohort=[];
 try{edits=JSON.parse(localStorage.getItem("indofin-study-v3")||"{}")}catch{}
 const tags=r=>edits[r.id]?.risks||r.risks,sector=r=>edits[r.id]?.sector||r.sector;
 const date=r=>new Date(r.date+"T12:00:00").toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"2-digit"});
 function options(id,values,caption){
  if(caption)$(id).add(new Option(caption,""));
  values.forEach(v=>$(id).add(new Option(v,v)));
 }
 options("s",sectors,"All sectors");options("t",[...new Set(rows.map(r=>r.topic))].sort(),"All topics");
 options("r",[...risks,"No clear risk"],"All risks");options("editS",sectors);options("model",names);$("model").value="FinBERT";
 options("origin",["ANTARA","CNBC Indonesia"],"Both sources");
 options("errors",["Sector error","Risk set error","Both correct"],"All test cases");
 function table(headers,lines){
  const t=make("table");[headers,...lines].forEach((line,i)=>{
   const row=t.insertRow();
   for(const item of line){const c=make(i?"td":"th");c.append(item);row.append(c)}
  });return t;
 }
 const rounded=n=>n.toFixed(3);
 $("settings").append(table(["Model","Selected","Threshold","Validation F1 mean"],names.map(k=>{
  const b=results[k].best;return [k,b.C?"C = "+b.C:"Epoch "+b.epoch,b.threshold,rounded(b.objective)];
 })));
 function evaluation(){
  const sample=$("sample").value;
  cohort=test.filter(r=>refs[r.id]&&(sample==="all"||(sample==="random"&&r.position<50)||(sample==="enriched"&&r.position>=50)||(sample==="multi"&&refs[r.id].risks.length>1)));
  const n=cohort.length;
  $("basis").textContent=n+" headlines · "+(refs===ai?"AI reference labels. Independent human validation is pending.":"Imported labels only.")+" P, R and F1 are macro averages. Exact requires all risk labels to match.";
  if(!n){["summary","matrix","binary"].forEach(k=>$(k).replaceChildren());return}
  const g=names.map(k=>grade(cohort,refs,results,k,sectors,risks)),active=g[names.indexOf($("model").value)];
  $("summary").replaceChildren(table(["Model","Sector P","R","F1","Correct","Risk P","R","F1","Exact","Both"],g.map((v,i)=>[names[i],...v.sector.map(rounded),v.accuracy+"/"+n,...v.risk.map(rounded),v.exact+"/"+n,v.joint+"/"+n])));
  function count(n,fn,title){
   const b=make("button",n);b.disabled=!n;b.title=title;b.setAttribute("aria-label",title+" "+n);
   b.onclick=()=>{reset();cell={fn,title};jump()};return b;
  }
  const short=["Bank","Cap","FX","Cross","Tech","Biz","Ins","NBF","Gov"];
  $("matrix").replaceChildren(table(["Actual",...short],active.cm.map((row,i)=>[sectors[i],...row.map((v,j)=>{
   const b=count(v,(a,s)=>a.sector===sectors[i]&&s===sectors[j],sectors[i]+" → "+sectors[j]);
   if(v)b.className=i===j?"hit":"miss";return b;
  })])));
  $("binary").replaceChildren(table(["Exposure","TP","FP","FN","TN","F1"],active.bin.map((line,i)=>{
   const k=risks[i],[a,b,c]=line;
   return [k,...line.map((v,j)=>count(v,(y,s,z)=>y.risks.includes(k)===(j%2===0)&&z.includes(k)===(j<2),k+" · "+["TP","FP","FN","TN"][j])),rounded(2*a/(2*a+b+c||1))];
  })));
 }
 $("file").onchange=async e=>{
  const f=e.target.files[0];if(!f)return;
  try{refs=parseLabels(await f.text(),test,sectors,risks);$("notice").textContent=Object.keys(refs).length+" imported. Reloading clears these labels.";reset();$("sample").value="all";render()}
  catch(err){$("notice").textContent=err.message}e.target.value="";
 };
 $("importer").onclick=()=>$("file").click();
 $("restore").onclick=()=>{refs=ai;$("notice").textContent="";reset();render()};
 function guesses(r){return Object.fromEntries(names.map(k=>[k,results[k].predictions[r.id]]))}
 const compare=obj=>table(["Model","Sector","Risk exposures"],names.map(k=>[k,obj[k][0],display(obj[k][1])]));
 let ix=0;
 function suggest(){
  const r=test[ix++%test.length];$("title").value=r.headline;$("prediction").replaceChildren(compare(guesses(r)));
 }
 $("example").onclick=suggest;
 $("prompt").textContent=offline?"Browse saved predictions. Use the local Python app for new text.":"Enter an English headline. First use loads the models.";
 $("title").readOnly=offline;$("try").querySelector("button").hidden=offline;
 if(offline){$("blind").href="IndoFin_Review.html";suggest()}
 $("try").onsubmit=async e=>{
  e.preventDefault();if(offline)return;const value=$("title").value;
  $("prediction").textContent="Loading predictions…";
  try{const res=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text:value})});
   if(!res.ok)throw Error();const ans=await res.json();if(value===$("title").value)$("prediction").replaceChildren(compare(ans))}
  catch{$("prediction").textContent="Check the server and the local checkpoints."}
 };
 $("title").oninput=()=>$("prediction").replaceChildren();
 const monthly=Array.from({length:12},(_,i)=>rows.filter(r=>r.date.startsWith("2026")&&Number(r.date.slice(5,7))===i+1&&/MSCI/i.test(r.headline)).length);
 monthly.forEach((n,i)=>{
  const el=make("div","",n===Math.max(...monthly)?"peak":"");el.style.height=80*n/Math.max(...monthly)+"%";
  el.append(make("b",n),make("span","Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ")[i]));$("trend").append(el)
 });
 function overview(){
  const counts={};
  for(const r of rows.filter(r=>r.date>="2026-11-16"))for(const k of tags(r)){
    const id=sector(r)+"|"+k;counts[id]=(counts[id]||0)+1;
  }
  $("watch").replaceChildren();
  Object.entries(counts).sort((a,b)=>b[1]-a[1]).slice(0,5).forEach(([id,n])=>{
   const [s,k]=id.split("|"),b=make("button","","pair"),el=make("span",s);
   el.append(make("small",k+" risk"));b.append(el,make("b",n+" →"));
   b.onclick=()=>{reset();recent=true;$("s").value=s;$("r").value=k;jump()};$("watch").append(b)
  })
 }
 function bars(){
  const isSector=screen==="sector",key=isSector?"s":"t",root=$(isSector?"sectorBars":"topicBars");
  root.replaceChildren();
  const counts={};for(const r of rows){const k=isSector?sector(r):r.topic;counts[k]=(counts[k]||0)+1}
  Object.entries(counts).sort((a,b)=>b[1]-a[1]).forEach(([k,n])=>{
   const b=make("button","","bars"+($(key).value===k?" active":"")),i=make("i"),e=make("em");
   e.style.width=100*n/Math.max(...Object.values(counts))+"%";i.append(e);b.append(make("span",k),i,make("b",n));
   b.onclick=()=>{$(key).value=$(key).value===k?"":k;jump()};root.append(b);
  });
 }
 const checks={Credit:"Check arrears, loan growth and provisions.",Liquidity:"Compare available cash with withdrawals and debt maturities.",Market:"Verify the price, currency or interest rate move.",Compliance:"Identify the rule, scope and effective date.",Operational:"Verify service interruptions, fraud reports and losses.",Strategic:"Look for a change in the business model or ownership."};
 for(const k of risks){
  const el=make("label"),box=make("input");box.type="checkbox";box.value=k;el.append(box," "+k);$("editR").append(el)
 }
 const picked=()=>[...$("editR").querySelectorAll("input:checked")].map(el=>el.value);
 $("editR").onchange=()=>$("action").textContent=picked().map(k=>checks[k]).join(" ")||"No clear risk. Save without any checked boxes if the headline gives no specific exposure.";
 function open(r){
  selected=r;$("info").textContent=r.source+" · "+r.date+" · "+r.topic+" · "+r.split;
  $("story").textContent=r.headline;$("original").textContent=r.original;$("source").href=r.url;
  $("models").replaceChildren(compare(guesses(r)),make("small",r.split==="test"?"Held out of training.":"Development example. Scores may reflect training exposure."));
  $("editS").value=sector(r);
  for(const b of $("editR").querySelectorAll("input"))b.checked=tags(r).includes(b.value);
  $("editR").onchange();$("flag").checked=!!edits[r.id]?.flag;$("note").value=edits[r.id]?.note||"";
  $("undo").hidden=!edits[r.id];$("detail").showModal()
 }
 function save(){try{localStorage.setItem("indofin-study-v3",JSON.stringify(edits))}catch{alert("Export a CSV before closing. Browser storage is unavailable.")}render()}
 $("apply").onclick=()=>{edits[selected.id]={sector:$("editS").value,risks:picked(),flag:$("flag").checked,note:$("note").value};save();$("detail").close()};
 $("undo").onclick=()=>{delete edits[selected.id];save();$("detail").close()};
 $("close").onclick=()=>$("detail").close();
 function reset(){["q","s","t","r","origin","errors"].forEach(k=>$(k).value="");page=0;recent=flagged=false;cell=null}
 function jump(){page=0;render();$("ledger").scrollIntoView()}
 $("msci").onclick=()=>{reset();$("q").value="MSCI";jump()};
 function matches(r){
  if(screen==="test"){
   const y=refs[r.id],[s,z]=results[$("model").value].predictions[r.id];
   if(cell&&!cell.fn(y,s,z))return false;
   const err=$("errors").value;
   if(err==="Sector error"&&s===y.sector||err==="Risk set error"&&same(z,y.risks)||err==="Both correct"&&(s!==y.sector||!same(z,y.risks)))return false
  }
  const risk=$("r").value;
  return (!recent||r.date>="2026-11-16")&&(!flagged||edits[r.id]?.flag)&&
   (!$("s").value||sector(r)===$("s").value)&&(!$("t").value||r.topic===$("t").value)&&
   (!risk||(risk==="No clear risk"?!tags(r).length:tags(r).includes(risk)))&&
   (!$("origin").value||r.source===$("origin").value)&&(r.headline+" "+r.original).toLowerCase().includes($("q").value.trim().toLowerCase());
 }
 function render(){
  const testing=screen==="test";
  if(testing)evaluation();else if(screen==="highlights")overview();else bars();
  const source=testing?cohort:rows;
  filtered=source.filter(matches);const total=Math.ceil(filtered.length/12);page=Math.max(0,Math.min(page,total-1));
  $("origin").hidden=testing;$("errors").hidden=!testing;
  $("heading").textContent=testing?"Test headlines":"News archive";
  $("count").textContent=filtered.length+" of "+source.length+" headlines"+(recent?" · Last 30 days":"")+(cell?" · "+cell.title:"")+" · Open a title to review it.";
  $("flags").textContent="Flagged ("+source.filter(r=>edits[r.id]?.flag).length+")";$("flags").classList.toggle("active",flagged);
  const root=$("list"),head=make("div","","record labels");
  ["Date","Headline","Sector","Topic","Risk","Flag"].forEach(k=>head.append(make("span",k)));root.replaceChildren(head);
  if(!filtered.length)root.append(make("p","No matching headlines. Reset filters or change sample."));
  for(const r of filtered.slice(12*page,12*page+12)){
   const row=make("div","","record"),b=make("button",r.headline,"headline");
   b.append(make("small",r.source+(r.original?" · Translated":" · English")+(edits[r.id]?.sector?" · Reviewed":"")));
   if(testing){
    const model=$("model").value,[s,z]=results[model].predictions[r.id],y=refs[r.id];
    b.append(make("small",model+" · "+s+" / "+display(z)),make("small","Reference · "+y.sector+" / "+display(y.risks)));
   }
   b.onclick=()=>open(r);row.append(make("time",date(r)),b);
   for(const [label,value] of [["Sector",sector(r)],["Topic",r.topic],["Risk",display(tags(r))]]){
    const e=make("span");e.append(make("small",label),value);row.append(e)
   }
   const f=make("button","⚑","tag"+(edits[r.id]?.flag?" active":""));f.setAttribute("aria-label","Flag "+r.headline);f.setAttribute("aria-pressed",!!edits[r.id]?.flag);
   f.onclick=()=>{const prev=edits[r.id]||{};edits[r.id]={...prev,flag:!prev.flag};save()};row.append(f);root.append(row)
  }
  $("pager").hidden=total<=1;$("prev").disabled=!page;$("next").disabled=page+1>=total;$("pages").textContent="Page "+(page+1)+" of "+total;
  $("export").disabled=!filtered.length;
 }
 $("q").oninput=()=>{page=0;render()};
 for(const k of ["s","t","r","origin","errors","sample","model"])$(k).onchange=()=>{page=0;if(["sample","model"].includes(k))cell=null;render()};
 $("clear").onclick=()=>{reset();render()};
 $("flags").onclick=()=>{const value=!flagged;reset();flagged=value;render()};
 for(const k of ["prev","next"])$(k).onclick=()=>{page+=k==="prev"?-1:1;render();$("ledger").scrollIntoView()};
 $("export").onclick=()=>{
  const quote=x=>'"'+String(x??"").replace(/^\s*[=+@-]/,"'$&").replaceAll('"','""')+'"';
  const lines=filtered.map(r=>[r.id,r.split,r.date,r.source,r.headline,r.original,sector(r),r.topic,display(tags(r)),...names.flatMap(k=>{const [s,z]=results[k].predictions[r.id];return [s,display(z)]}),!!edits[r.id]?.flag,edits[r.id]?.note,r.url].map(quote).join(","));
  lines.unshift("id,split,date,source,headline,original,sector,topic,risks,lr_sector,lr_risks,bilstm_sector,bilstm_risks,finbert_sector,finbert_risks,flagged,note,url");
  const a=make("a");a.download="IndoFin_review.csv";a.href=URL.createObjectURL(new Blob(["\uFEFF"+lines.join("\r\n")],{type:"text/csv"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
 };
 function nav(){
  const screens=["highlights","sector","topics","test"];screen=screens.includes(location.hash.slice(1))?location.hash.slice(1):screens[0];
  for(const k of screens)$(k).hidden=k!==screen;
  for(const a of document.querySelectorAll("nav a")){if(a.hash==="#"+screen)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")}
  reset();render();window.scrollTo(0,0)
 }
 window.addEventListener("hashchange",nav);nav();
}
