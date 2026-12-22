"use strict";

function shiftDay(day, n) {
  const date = new Date(day+"T00:00:00Z");
  date.setUTCDate(date.getUTCDate()+n);
  return date.toISOString().slice(0,10);
}

function coverage(rows, name) {
  const items = rows.filter(r=>r.tags.includes(name));
  const negative = items.filter(r=>r.bert==="negative").length;
  const other = items.filter(r=>r.baseline==="negative").length;
  const complete = items.every(r=>r.bert && r.baseline);
  return {items, total:rows.length, count:items.length, share:items.length/rows.length,
          negative, other, complete};
}

function editionStats(archive, edition, banks) {
  const size = banks ? 7 : 1;
  const days = Array.from({length:28+size}, (_,i)=>shiftDay(edition,i-28-size));
  const daily = days.map(day=>archive.days[day]);
  const prior = daily.slice(0,28).flat();
  const current = daily.slice(28).flat();
  return archive[banks?"banks":"topics"].map(name=>{
    const now = coverage(current,name);
    const before = coverage(prior,name);
    const surge = now.count>=3 && now.share>=2*before.share;
    const alert = surge && now.negative>=2;
    const points = days.map((day,i)=>({day,...coverage(daily[i],name)}));
    return {name,now,before,alert,surge,points,change:now.share-before.share};
  }).sort((a,b)=>Number(b.alert)-Number(a.alert) || b.change-a.change || b.now.count-a.now.count);
}

if (typeof module!=="undefined" && module.exports) module.exports = {editionStats, shiftDay};

// Editorial notes only appear alongside the exact set of titles they describe.
const issueNotes = [
  [[781808,782015,782032,782070], "Withdrawal complaints draw responses from OJK and MNC Bank",
   "Only one of the two withdrawal stories names a bank. A separate earnings report describes a decline in deposits.",
   "Check whether both complaints refer to the same incident before attributing them to a bank."],
  [[782143,782148,782150,782294], "OJK announces sanctions in three capital market cases",
   "Two headlines report the same case count. The other stories name BOGA directors and Supra Sekuritas."],
  [[785487,785493,785514,785579,785621], "Late repayments weigh on leasing and online lending",
   "The reports cover five leasing companies and lower profits at online lenders. One headline also describes OJK’s warning to banks."],
  [[787457,787582,787630,787663], "Banks compete for deposits as rates reach 6%",
   "One headline links tight liquidity to a debt downgrade at a Buma subsidiary. The other three cover bank funding.",
   "Separate the issuer downgrade from deposit competition. Check the currencies and maturities behind the advertised rates."],
  [[787399,787489,787493], "OJK sanctions feature in two market stories",
   "The third report describes a possible penalty for insurers. Counting it as a new enforcement action would overstate the total."],
  [[788132,788148,788193], "OJK reports sanctions in ten capital market cases",
   "Another headline names four people in the HOMI case. A third discusses possible fines over financial reporting."],
  [[789270,789272,789314,789339], "A bank closure roundup and a robbery lead a thin news day",
   "The closure list and robbery report concern unrelated events. The closure count is cumulative through November.",
   "Check the dates of the closures. A cumulative list gives little information about the pace of recent failures."],
  [[791535,791536,791624,791658,791668,791684,791691], "Foreign investors buy selected stocks despite a net outflow",
   "One report describes foreign selling in the first session. Another lists ten stocks foreign investors bought."],
  [[791563,791617,791625,791649,791676,791682,791707], "Rupiah closes at 18,380 per dollar after opening at 18,360",
   "Two headlines describe the currency as undervalued. The opening and closing quotes show a loss of 20 rupiah per dollar during the day."],
  [[786114,786298,786958,787175], "Foreign selling puts BCA shares in the news",
   "Two of four mentions concern share sales. The others cover account fees and a competitor’s comparison.",
   "Compare foreign net selling in BBCA with the wider banking index. Equity flows alone say little about deposit withdrawals."],
  [[781808,782065,782070], "MNC Bank responds to questions over customer withdrawals",
   "A separate quarterly report describes lower profits and deposits. A third headline quotes OJK in response to a rumour.",
   "Read the bank’s response to BEI alongside the quarterly deposit figures. The two reports cover different time periods."],
  [[781808,782065,782070,782140,782162], "MNC Bank’s deposits and share price come under scrutiny",
   "Reports compare deposits over a year and the share price over ten months. Neither measures daily withdrawals."],
  [[781808,782065,782070,782140,782162,782672], "OJK asks MNC Bank to resolve customer complaints",
   "The regulator’s request follows reports of withdrawal difficulties. Other coverage concerns deposits and earnings."],
  [[781808,782065,782070,782140,782162,782672,783310], "Withdrawal complaints keep MNC Bank in the news",
   "A follow-up reconstructs the customer complaints mentioned in an earlier report. Another story covers OJK’s response."],
  [[782140,782162,782672,783310], "Reports revisit MNC Bank’s handling of withdrawals",
   "Two articles describe complaints and the regulatory response. Two others discuss the share price and deposit balances."],
  [[791674,791679,791689,791712,791718,791721], "Lawmakers outline limits on insurance guarantees",
   "Two reports discuss a proposed Rp500 million cap and who qualifies. A separate story covers eight insurers under special supervision.",
   "Verify the proposed cap with LPS and the supervision list with OJK. The headlines don’t establish which insurers would qualify."],
  [[786130,786176,786188,786202,786214,786228,786277], "Capital shortfalls and medical costs draw attention to insurers",
   "One report counts 30 firms below a capital requirement. The others include stories on medical costs and falling profits."],
  [[788584,788701,788702,788780,788781,788792,788800], "Rupiah ends at 18,335 per dollar as reports cite levels near 18,400",
   "Several headlines use the session’s weaker exchange rate. The closing report gives a different figure."],
  [[791028,791187,791229,791245], "Loan misconduct allegations draw more coverage than rates",
   "Two reports describe alleged misuse of credit. Another covers a rise in lending rates."],
  [[789718,789744,789751,789771,789808,789813], "Deposit guarantee rate rises to 4.25%",
   "Two headlines report the same rate decision. One announces the increase, the other explains the reasons behind it."],
  [[790193,791188,791558], "MNC Bank responds to reports of withdrawal limits",
   "Two reports discuss cash withdrawals. The third covers a cancelled merger.",
   "Check the dates and scope of the reported limit against the bank’s statement. Both withdrawal headlines might refer to the same restriction."],
  [[791536,791556,791638,791668,791730], "IHSG gives up its opening gain and closes 0.97% lower",
   "A report on foreign buying in ten stocks runs against the broader index move."],
  [[791558,791604,791619,791678], "BRI’s wealth business accounts for three of four banking stories",
   "The fourth story concerns reported withdrawal limits at MNC Bank."],
  [[791599,791713], "OJK fines feature in two reports", "One covers affiliate transactions. The other concerns ALMI."],
  [[791558,791649], "Cash withdrawals and monetary policy share a label",
   "A report on a customer withdrawal limit and a policy discussion describe different issues."],
];

function setupBrief(archive) {
  const $ = id=>document.getElementById(id);
  const pct = n=>(n*100).toFixed(1)+"%";
  const short = day=>new Date(day+"T12:00:00").toLocaleDateString("en-GB",{day:"numeric",month:"short"});
  const label = day=>short(day)+" "+day.slice(0,4);
  const {editions} = archive;
  const picker = $("edition");
  for(const d of [...editions].reverse()) picker.add(new Option(label(d),d));
  picker.value=editions.at(-1);
  let banks, stats, selected, unit="share";
  const cache = new Map();
  let pinned;
  function getStats(day,weekly=banks) {
    const key = day+weekly;
    if(!cache.has(key)) cache.set(key,editionStats(archive,day,weekly));
    return cache.get(key);
  }

  function archiveMenu() {
    const menu = $("alerts");
    menu.replaceChildren();
    for(const day of [...editions].reverse()) {
      for(const s of getStats(day).filter(s=>s.alert)) {
        menu.add(new Option(short(day)+" · "+s.name, day+"|"+s.name));
      }
    }
    const n = menu.length;
    menu.add(new Option(n ? "Browse "+n+" alerts" : "No alerts in archive",""),0);
    menu.disabled = !n;
    menu.value = "";
  }

  function watchlist() {
    $("watch-title").textContent = banks ? "Bank mentions" : "Market watch";
    $("watch-intro").textContent = (banks?"Week ending ":"Coverage on ")+short(shiftDay(picker.value,-1))+
      " vs. the prior 28 days";
    const watch = $("watch");
    watch.innerHTML = '<div class="watch-row watch-head"><span>'+(banks?"Bank":"Topic")+
      '</span><span>7 days</span><span>Share</span><span>Δ pp</span></div>';
    for(const s of stats) {
      const button = document.createElement("button");
      button.className = "watch-row";
      button.setAttribute("aria-pressed",s===selected);
      const points = s.points.slice(-7);
      const max = Math.max(.001,...points.map(p=>p.share));
      const line = points.map((p,i)=> (i*11)+","+(21-18*p.share/max)).join(" ");
      const delta = (s.change>0?"+":"")+(s.change*100).toFixed(1);
      button.innerHTML = '<span></span><svg aria-hidden="true" viewBox="0 0 66 24"><polyline fill="none" stroke="currentColor" stroke-width="1.6" points="'+line+
        '"/></svg><span>'+pct(s.now.share)+'</span><span>'+delta+'</span>';
      button.firstChild.textContent=s.name;
      if(s.alert) button.classList.add("flagged");
      button.setAttribute("aria-label",s.name+(s.alert?", coverage alert":"")+", "+s.now.count+" headlines, "+
        pct(s.now.share)+", change "+delta+" percentage points");
      button.onclick = ()=>{
        pinned=s.name;
        showSubject(s);
        if(window.matchMedia("(max-width:850px)").matches) $("brief").scrollIntoView();
      };
      watch.append(button);
    }
    $("rule").textContent = "Δ pp is the change in percentage points. A red square marks at least three headlines, double the usual share and two or more negative IndoBERT labels.";
  }

  function plot() {
    const root=$("timeline");
    if(!root.clientWidth || !selected) return;
    const {name,points,before}=selected;
    const share = unit==="share";
    const value = p=>share?p.share*100:p.count;
    const ref = share?before.share*100:before.count/28;
    const w=root.clientWidth, h=194, left=34, top=15, bottom=h-29;
    const step=(w-left-5)/points.length;
    const peak=Math.max(ref,...points.map(value));
    const tick=Math.max(1,Math.ceil(peak/3));
    const y=n=>bottom-(bottom-top)*n/(3*tick);
    const x=i=>left+(i+.5)*step;
    const format=n=>n.toFixed(1)+(share?"%":"");
    $("figure-title").textContent=name+" by day";
    $("average").textContent="Prior 28 days · "+format(ref)+(share?"":" per day");
    document.querySelectorAll("[data-unit]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.unit===unit));
    let svg='<svg aria-hidden="true" width="100%" height="'+h+'" viewBox="0 0 '+w+' '+h+'">';
    if(banks) svg+='<rect x="'+(left+28*step)+'" y="'+top+'" width="'+7*step+'" height="'+(bottom-top)+'" fill="#eff0f1"/>';
    for(let i=0;i<=3;i++) {
      const v=i*tick;
      svg+='<path d="M'+left+' '+y(v)+'H'+(w-5)+'" stroke="#dddfe2"/><text x="'+(left-7)+'" y="'+(y(v)+4)+'" text-anchor="end">'+v+(share?"%":"")+'</text>';
    }
    points.forEach((p,i)=>{
      const v=value(p), neg=p.count?v*p.negative/p.count:0;
      const rect=(a,b,fill)=>'<rect x="'+(x(i)-step*.34)+'" width="'+(step*.68)+'" y="'+y(a)+'" height="'+Math.max(0,y(b)-y(a))+'" fill="'+fill+'"/>';
      svg+=rect(v,neg,"#b7bbc1")+rect(neg,0,"#c41228");
      const last=i===points.length-1;
      if(last || (i% (w<470?14:7)===0 && points.length-i>4)) {
        svg+='<text y="'+(h-6)+'" text-anchor="'+(last?'end':i?'middle':'start')+'" x="'+(last?w-5:i?x(i):left)+'">'+short(p.day)+'</text>';
      }
    });
    if(ref) svg+='<path d="M'+left+' '+y(ref)+'H'+(w-5)+'" stroke="#383a40" stroke-dasharray="4 4"/>';
    root.innerHTML=svg+'</svg>';
    const readout=$("chart-readout");
    const describe=p=>short(p.day)+" · "+p.count+" of "+p.total+" headlines ("+pct(p.share)+") · "+
      p.negative+" negative"+(p.complete?"":" · incomplete scores");
    const summary=short(points[0].day)+" to "+short(points[27].day)+" · "+before.count+" of "+before.total.toLocaleString("en-US")+" headlines"+
      (banks?". Shading marks the selected week.":".")+" Red bars show IndoBERT’s negative labels.";
    readout.textContent=summary;
    const slider=document.createElement("input");
    slider.type="range";
    slider.min=0;
    slider.max=points.length-1;
    slider.value=slider.max;
    slider.setAttribute("aria-label","Inspect daily coverage for "+name);
    slider.setAttribute("aria-valuetext",describe(points.at(-1)));
    slider.style.left=left+"px";
    slider.style.width=step*points.length+"px";
    const cursor=document.createElement("div");
    cursor.className="cursor";
    cursor.hidden=true;
    function inspect(i) {
      i=Math.max(0,Math.min(points.length-1,i));
      slider.value=i;
      slider.setAttribute("aria-valuetext",describe(points[i]));
      cursor.hidden=false;
      cursor.style.left=x(i)+"px";
      readout.textContent=describe(points[i]);
    }
    function reset() { cursor.hidden=true; readout.textContent=summary; }
    slider.onpointermove=e=>inspect(Math.floor((e.clientX-slider.getBoundingClientRect().left)/step));
    slider.oninput=slider.onfocus=()=>inspect(Number(slider.value));
    slider.onpointerleave=slider.onblur=reset;
    root.append(slider,cursor);
  }


  function sources() {
    const {now}=selected;
    const all=now.items;
    const scope=$("scope");
    const filters={all:r=>true,negative:r=>r.bert==="negative",diff:r=>r.bert && r.baseline && r.bert!==r.baseline};
    const rows=all.filter(filters[scope.value]).reverse();
    const root=$("sources");
    root.replaceChildren();
    $("sources-title").textContent="Source headlines ("+rows.length+")";
    scope.disabled=!all.length;
    if(!rows.length) {
      root.textContent=all.length?"No matches. Select all headlines to see the full list.":
        "No matching titles in this period. Choose an earlier edition or another subject.";
      return;
    }
    const heading=document.createElement("div");
    heading.className="source-row source-head";
    heading.innerHTML="<span>"+(banks?"Date":"WIB")+"</span><span>CNBC Indonesia</span><span>IndoBERT</span><span>TF-IDF</span>";
    root.append(heading);
    for(const r of rows) {
      const row=document.createElement("div");
      row.className="source-row";
      const time=document.createElement("time");
      time.textContent=banks?short(r.day):r.time;
      time.dateTime=r.day+"T"+r.time+"+07:00";
      const link=document.createElement(r.url?"a":"span");
      link.lang="id";
      link.textContent=r.title;
      if(r.url) {
        link.href=r.url;
        link.target="_blank";
        link.rel="noopener noreferrer";
      }
      row.append(time,link);
      for(const [model,v] of [["IndoBERT",r.bert],["TF-IDF",r.baseline]]) {
        const cell=document.createElement("span");
        const prefix=document.createElement("small");
        prefix.textContent=model+" ";
        cell.className=v||"";
        cell.append(prefix,v?v[0].toUpperCase()+v.slice(1):"Unscored");
        row.append(cell);
      }
      root.append(row);
    }
  }

  function compare() {
    const {now,surge}=selected;
    const root=$("comparison");
    root.replaceChildren();
    $("sensitivity").textContent="";
    if(!now.complete || !now.count) {
      root.textContent=now.count?"Some scores are missing. Run python -m indofin.score_archive to refresh them.":
        "No headlines to compare in this period.";
      return;
    }
    for(const [key,n] of [["IndoBERT",now.negative],["TF-IDF + LR",now.other]]) {
      const row=document.createElement("div");
      row.innerHTML="<span>"+key+"</span><b>"+n+" of "+now.count+" negative</b>";
      root.append(row);
    }
    const diff=now.items.filter(r=>r.bert!==r.baseline).length;
    const sensitivity=surge && (now.negative>=2)!==(now.other>=2);
    $("sensitivity").textContent=sensitivity?(now.negative>=2?
      "With the baseline’s labels, this alert disappears. Check the headlines where the models differ.":
      "The baseline would trigger an alert here. IndoBERT falls below the two-negative threshold."):
      (diff?"The models disagree on "+diff+(diff===1?" headline.":" headlines."):"The models agree on every label in this selection.");
  }

  function showSubject(s) {
    selected=s;
    const {now,before,name,points,change}=s;
    const last=points.at(-1).day;
    $("subject").textContent=(s.alert?"Coverage alert · ":"")+name;
    $("period").textContent=banks?"Week ending "+label(last):label(last)+" · WIB";
    const note=issueNotes.find(([ids])=>ids.length===now.count && now.items.every(r=>ids.includes(r.id)));
    const trend=pct(now.share)===pct(before.share)?"holds at":change>0?"rises to":"falls to";
    const noun=banks?name+" coverage":"Coverage of "+name.toLowerCase();
    const fallback=!now.count?"No headlines on "+name+" this "+(banks?"week":"day"):
      (name==="IHSG"?"IHSG coverage":noun)+" "+trend+" "+pct(now.share);
    $("lead").textContent=note?.[1]||fallback;
    const evidence=name+" appeared in "+now.count+" of "+now.total+
      " headlines ("+pct(now.share)+"), compared with "+pct(before.share)+" over the previous 28 days.";
    $("deck").textContent=note?note[2]+" "+evidence:evidence;
    if(!note && now.count) {
      const latest=now.items.at(-1);
      const quote=document.createElement("a");
      quote.textContent="“"+latest.title+"”";
      quote.lang="id";
      if(latest.url) {
        quote.href=latest.url;
        quote.target="_blank";
        quote.rel="noopener noreferrer";
      }
      $("deck").append(" Latest headline · ",quote);
    }
    $("followup").textContent=note?.[3] || archive.checks[name] ||
      "Check "+name+"’s disclosures for the dates in the reports. A headline naming several banks might describe only one of them.";
    $("scope").value="all";
    $("watch").querySelectorAll("button").forEach((b,i)=>b.setAttribute("aria-pressed",stats[i]===s));
    plot();
    sources();
    compare();
  }

  function showEdition(day,name=pinned) {
    picker.value=day;
    $("older").disabled=day===editions[0];
    $("newer").disabled=day===editions.at(-1);
    $("alerts").value="";
    stats=getStats(day);
    watchlist();
    showSubject(stats.find(s=>s.name===name)||stats[0]);
  }
  picker.onchange=()=>showEdition(picker.value);
  $("older").onclick=()=>showEdition(editions[editions.indexOf(picker.value)-1]);
  $("newer").onclick=()=>showEdition(editions[editions.indexOf(picker.value)+1]);
  $("alerts").onchange=e=>{
    if(!e.target.value) return;
    pinned=undefined;
    showEdition(...e.target.value.split("|"));
    $("brief").scrollIntoView();
  };
  $("scope").onchange=sources;
  document.querySelectorAll("[data-unit]").forEach(b=>b.onclick=()=>{unit=b.dataset.unit;plot();});
  new ResizeObserver(plot).observe($("timeline"));
  window.addEventListener("beforeprint",plot);
  window.addEventListener("afterprint",plot);
  // Compare decisions with the same window and topic rules, varying only sentiment.
  const signals=editions.flatMap(day=>getStats(day,false)).filter(s=>s.surge && s.now.complete);
  const both=signals.filter(s=>s.alert && s.now.other>=2).length;
  const bertOnly=signals.filter(s=>s.alert && s.now.other<2).length;
  const baseOnly=signals.filter(s=>!s.alert && s.now.other>=2).length;
  $("robustness").textContent="Across "+editions.length+" editions, "+both+
    " daily topic alerts pass with either model. Another "+bertOnly+" pass only with IndoBERT and "+
    baseOnly+" only with the baseline. This comparison excludes bank windows and incomplete scores. Agreement measures sensitivity to model choice, not alert accuracy.";
  return useBanks=>{
    const same=banks===useBanks;
    banks=useBanks;
    if(!same) {pinned=undefined; archiveMenu();}
    showEdition(picker.value,same?selected?.name:null);
  };
}
