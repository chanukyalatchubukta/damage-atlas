(() => {
  const canvas=$("scene-canvas"), ctx=canvas.getContext("2d");
  const fields=["left","top","right","bottom"].map(k=>$("coord-"+k));
  let source=null, file=null, anchor=null, box=null, generation=0;
  function paint() {
    if(!source)return;
    ctx.drawImage(source,0,0,canvas.width,canvas.height);
    if(!box)return;
    const sx=canvas.width/source.naturalWidth,sy=canvas.height/source.naturalHeight;
    ctx.lineWidth=3;ctx.strokeStyle="#eaff50";
    ctx.strokeRect(box[0]*sx,box[1]*sy,(box[2]-box[0])*sx,(box[3]-box[1])*sy);
  }
  function select(coords){
    box=coords;
    fields.forEach((el,i)=>el.value=box?box[i]:"");
    paint();
  }
  function point(e){
    const r=canvas.getBoundingClientRect();
    return [Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*source.naturalWidth),
            Math.round(Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))*source.naturalHeight)];
  }
  canvas.onpointerdown=e=>{if(!source)return;anchor=point(e);canvas.setPointerCapture(e.pointerId)};
  canvas.onpointermove=e=>{
    if(!anchor)return;
    const q=point(e);
    select([Math.min(anchor[0],q[0]),Math.min(anchor[1],q[1]),Math.max(anchor[0],q[0]),Math.max(anchor[1],q[1])]);
  };
  canvas.onpointerup=e=>{canvas.onpointermove(e);anchor=null};
  canvas.onpointercancel=()=>{anchor=null};
  fields.forEach(el=>el.oninput=()=>{box=fields.map(f=>f.valueAsNumber);paint()});
  async function show(f,coords=null){
    const ticket=++generation;
    source=null;file=null;box=null;anchor=null;$("scene-editor").hidden=true;
    if(!f)return;
    const im=new Image(),url=URL.createObjectURL(f);
    try{im.src=url;await im.decode()}finally{URL.revokeObjectURL(url)}
    if(ticket!==generation)return;
    if(im.naturalWidth*im.naturalHeight>16000000)throw new Error("Select a scene under 16 megapixels.");
    file=f;source=im;
    canvas.width=Math.min(im.naturalWidth,900);canvas.height=Math.round(canvas.width*im.naturalHeight/im.naturalWidth);
    $("scene-editor").hidden=false;select(coords);$("scene-message").textContent="";
  }
  $("scene-file").onchange=e=>show(e.target.files[0]).catch(err=>$("scene-message").textContent=err.message);
  $("scene-demo").onclick=async()=>{
    try{
      const [r,m]=await Promise.all([fetch("/static/context-sample.png"),api("/api/samples/scene")]);
      if(!r.ok)throw new Error("Sample scene unavailable.");
      const sample=m;await show(new File([await r.blob()],sample.scene+".png",{type:"image/png"}),sample.box);
      $("scene-file").value="";$("scene-incident").value=sample.event;$("scene-hazard").value=sample.hazard;
    }catch(err){$("scene-message").textContent=err.message}
  };
  $("scene-form").onsubmit=async e=>{
    e.preventDefault();
    const button=e.submitter;button.disabled=true;
    try{
      if(!file||!box||!box.every(Number.isFinite))throw new Error("Select a scene and mark one building.");
      const fd=new FormData();fd.append("images",file);fd.append("building_box",JSON.stringify(box));
      fd.append("hazard",$("scene-hazard").value);fd.append("incident",$("scene-incident").value);
      $("scene-message").textContent="Assessing the marked building…";
      const r=await api("/api/assessments",{method:"POST",body:fd});
      $("search").value="";$("filter").value="All statuses";await refresh();
      $("scene-message").textContent="Assessment saved.";tab("records");await detail(records.find(x=>x.id===r.ids[0]));
    }catch(err){$("scene-message").textContent=err.message}finally{button.disabled=false}
  };
})();
