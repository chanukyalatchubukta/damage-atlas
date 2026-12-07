const $ = id => document.getElementById(id);
const levels = ["no-damage","minor-damage","major-damage","destroyed"];
const names = ["No damage","Minor damage","Major damage","Destroyed"];
const title = key => names[levels.indexOf(key)] || key;
const pct = x => (x*100).toFixed(1)+"%";
let files=[], records=[];
function node(tag,text,cls) {
  const el=document.createElement(tag);
  if(text!==undefined) el.textContent=text;
  if(cls) el.className=cls;
  return el;
}
async function api(url, options) {
  const res=await fetch(url,options);
  if(!res.ok) {
    const payload=await res.json().catch(()=>({}));
    throw new Error(payload.error || "Request failed ("+res.status+").");
  }
  return res.json();
}
function tab(id) {
  document.querySelectorAll("main>section").forEach(s=>s.hidden=s.id!==id);
  document.querySelectorAll("[data-tab]").forEach(b=>b.classList.toggle("active",b.dataset.tab===id));
}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>tab(b.dataset.tab));
function choose(items) {
  files=[...items];
  $("selected").replaceChildren(...files.map(f=>node("li",f.name)));
  $("message").textContent="";
}
$("images").onchange=e=>choose(e.target.files);
const drop=$("drop");
drop.ondragover=e=>{e.preventDefault();drop.classList.add("over")};
drop.ondragleave=()=>drop.classList.remove("over");
drop.ondrop=e=>{e.preventDefault();drop.classList.remove("over");choose(e.dataTransfer.files)};
$("sample").onclick=async()=>{
  try {
    const sample=await Promise.all(levels.map(async (key,i)=>{
      const res=await fetch("/examples/"+key+".jpg");
      if(!res.ok) throw new Error("Sample imagery unavailable.");
      return new File([await res.blob()],"sample-building-"+(i+1)+".jpg",{type:"image/jpeg"});
    }));
    choose(sample);
    if($("hazard")) $("hazard").value="Hurricane";
    $("incident").value="Hurricane Florence sample";
  } catch(err){$("message").textContent=err.message}
};
$("upload").onsubmit=async e=>{
  e.preventDefault();
  if(!files.length || files.length>16){$("message").textContent="Choose 1–16 building images.";return}
  const fd=new FormData();fd.append("incident",$("incident").value); fd.append("hazard",$("hazard")?.value || "Unknown");

  files.forEach(f=>fd.append("images",f));
  $("run").disabled=true;$("message").textContent="Assessing buildings…";
  try {
    await api("/api/assessments",{method:"POST",body:fd});
    choose([]);$("images").value="";$("filter").value="All statuses";$("search").value="";
    await refresh();tab("records");
  } catch(err){$("message").textContent=err.message}
  finally{$("run").disabled=false}
};
async function refresh(){
  records=await api("/api/assessments");
  $("count").textContent=records.length;
  $("pending").textContent=records.filter(r=>r.status==="Needs review").length;
  $("reviewed").textContent=records.filter(r=>r.status==="Reviewed").length;
  render();
}
function render(){
  const query=$("search").value.toLowerCase();
  const rows=records.filter(r=>(r.incident+" "+r.filename).toLowerCase().includes(query) &&
    ($("filter").value==="All statuses" || r.status===$("filter").value));
  $("list").replaceChildren(...rows.map(r=>{
    const row=node("div",undefined,"row"), img=node("img"), info=node("div");
    img.src="/api/assessments/"+r.id+"/image";img.alt="";img.loading="lazy";
    info.append(node("b",r.filename),node("small",r.incident+" · "+title(r.reviewed_label||r.prediction)));
    const btn=node("button","Details","secondary");btn.onclick=()=>detail(r);
    row.append(img,info,node("span",r.status,"status"),btn); return row;
  }));
  if(!rows.length) $("list").append(node("p",records.length?"No matching assessments.":"Your assessed buildings will appear here.","empty"));
}
$("search").oninput=render;$("filter").onchange=render;
$("close").onclick=()=>$("detail").close();
async function detail(r){
  const body=$("detailbody");body.replaceChildren(node("h2",r.filename),node("p",r.incident+" · Hazard: "+r.hazard));
  const image=node("img",undefined,"detailimg");image.src="/api/assessments/"+r.id+"/image";image.alt="Uploaded building crop";
  if(r.marked_scene){
    const context=node("img",undefined,"detailimg");
    context.src="/api/assessments/"+r.id+"/context";context.alt="Scene window with the assessed building outlined";
    body.append(node("h3","Marked building and surroundings"),context,node("h3","Building detail"));
  }
  if(r.paired){
    const before=node("img",undefined,"detailimg");
    before.src="/api/assessments/"+r.id+"/before";
    before.alt="Before-disaster building crop";
    const frame=node("div",undefined,"compare-frame");
    const overlay=node("div",undefined,"compare-overlay");
    overlay.append(before);frame.append(image,overlay);
    const slider=node("input");slider.type="range";slider.min="0";slider.max="100";slider.value="50";slider.id="comparison-position";
    const label=node("label","Compare before and after");label.htmlFor=slider.id;
    slider.oninput=()=>overlay.style.clipPath="inset(0 "+(100-Number(slider.value))+"% 0 0)";
    const dates=node("div",undefined,"compare-dates");dates.append(node("span","Before"),node("span","After"));
    body.append(label,frame,slider,dates);
  }else{body.append(image)}
  body.append(node("h3","Model prediction · "+title(r.prediction)));
  levels.forEach((key,i)=>{
    const line=node("div",undefined,"barlabel"), bar=node("progress");
    line.append(node("span",title(key)),node("b",pct(r.scores[i])));bar.max=1;bar.value=r.scores[i];body.append(line,bar);
  });
  body.append(node("small","Model "+r.model+" · "+new Date(r.created).toLocaleString()));
  const form=node("form",undefined,"reviewform"),select=node("select"),note=node("textarea");
  const label=node("label","Reviewer decision");label.htmlFor="reviewlabel";select.id="reviewlabel";
  levels.forEach(key=>{const option=node("option",title(key));option.value=key;select.append(option)});
  select.value=r.reviewed_label||r.prediction;
  const noteLabel=node("label","Review note");noteLabel.htmlFor="reviewnote";note.id="reviewnote";note.maxLength=600;note.value=r.note||"";
  const save=node("button","Save review","primary"),msg=node("p");msg.setAttribute("role","status");
  form.append(label,select,noteLabel,note,save,msg);body.append(form);
  form.onsubmit=async e=>{
    e.preventDefault();save.disabled=true;
    try{
      await api("/api/assessments/"+r.id+"/reviews",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({label:select.value,note:note.value})});
      await refresh();$("detail").close();
    } catch(err){msg.textContent=err.message;save.disabled=false}
  };
  if(!$("detail").open)$("detail").showModal();
  try{
    const entries=await api("/api/assessments/"+r.id+"/reviews");
    if(!form.isConnected)return;
    if(entries.length)body.append(node("h3","Review history"));
    entries.forEach(v=>body.append(node("p",new Date(v.changed).toLocaleString()+" · "+title(v.label)+(v.note?" · "+v.note:""))));
  }catch(err){msg.textContent=err.message}
}
refresh().catch(err=>{$("message").textContent=err.message});


async function assessPair(useSample) {
  const form=$("paired-form"), status=$("paired-message");
  const buttons=form.querySelectorAll("button");
  buttons.forEach(button=>button.disabled=true);
  try {
    const data=new FormData();
    for(const when of ["before","after"]){
      let file=$("paired-"+when).files[0];
      if(useSample){
        const res=await fetch("/static/sample-"+when+".png");
        if(!res.ok)throw new Error("Sample pair unavailable.");
        file=new File([await res.blob()],"sample-"+when+".png",{type:"image/png"});
      }
      if(!file)throw new Error("Choose one before image and one after image.");
      data.append(when==="before"?"before":"images",file);
    }
    data.append("hazard",useSample?"Tornado":$("pair-hazard").value);
    data.append("incident",useSample?"Held-out building pair":$("paired-incident").value);
    status.textContent="Comparing building images…";
    const response=await api("/api/assessments",{method:"POST",body:data});
    $("filter").value="All statuses";$("search").value="";
    await refresh();
    form.reset();status.textContent="";
    tab("records");await detail(records.find(row=>row.id===response.ids[0]));
  }catch(error){status.textContent=error.message}
  finally{buttons.forEach(button=>button.disabled=false)}
}
$("paired-form").onsubmit=event=>{event.preventDefault();assessPair(false)};
$("paired-demo").onclick=()=>assessPair(true);

function selectWorkflow(name){
  for(const button of document.querySelectorAll("[data-workflow]")){
    const selected=button.dataset.workflow===name;
    button.setAttribute("aria-pressed",String(selected));
    $("workflow-"+button.dataset.workflow).hidden=!selected;
  }
}
document.querySelectorAll("[data-workflow]").forEach(button=>button.onclick=()=>selectWorkflow(button.dataset.workflow));
