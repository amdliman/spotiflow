// Executed by the installed desktop WebKit engine against the generated local file.
(()=>{
 try{
  const check=(value,message)=>{if(!value)throw Error(message);};
  const input=(id,event="input")=>el(id).dispatchEvent(new Event(event));
  const hasColor=(id,kind,row,col)=>{
   const ctx=el(id).getContext("2d");
   const x=col===undefined?0:Math.max(0,Math.round((col+.5)*2)-6);
   const y=row===undefined?0:Math.max(0,Math.round((row+.5)*2)-6);
   const p=ctx.getImageData(x,y,col===undefined?512:13,row===undefined?512:13).data;
   for(let j=0;j<p.length;j+=4){
    const [r,g,b]=p.subarray(j,j+3);
    if(kind==="TP"&&g>r+30&&g>b+30 || kind==="FP"&&r>g+40&&r>b+40 ||
       kind==="FN"&&b>r+50&&b>g+30 || kind==="rejected"&&r>b+70&&g>b+40)return true;
   }return false;
  };
  check(!el("markers").checked&&!el("ring").checked&&el("size").value==="256","initial clean state");
  for(let i=0;i<6;i++){
   el("frame").value=i;input("frame","change");el("full").click();
   const k=current.known,[r,c]=k.pixel_rc;
   check(el("fid").textContent===frames[i].crystal.frame_id,"ID "+i);
   check(el("identity").textContent.includes(frames[i].crystal.material_id),"material "+i);
   for(const [id,v] of Object.entries({linear:k.linear/globalWhite,fixed:k.fixed,adaptive:k.adaptive,pots:k.pots_display})){
    const actual=el(id).getContext("2d").getImageData(2*c+1,2*r+1,1,1).data;
    check(actual[0]===Math.round(255*Math.min(1,v))&&actual[0]===actual[1]&&actual[1]===actual[2],"native pixel "+i+" "+id);
   }
   const b=el("linear").getBoundingClientRect();
   el("linear").dispatchEvent(new PointerEvent("pointermove",{clientX:b.left+(c+.5)*b.width/256,
                                                           clientY:b.top+(r+.5)*b.height/256}));
   check(el("cursor").textContent.includes("Row "+r+" · column "+c),"cursor "+i);
   el("markers").click();
   for(const id of names)check(hasColor(id,"TP",...(id==="pots"?k.ref_rc:k.pred_rc)),"TP endpoint "+i+" "+id);
   for(const kind of ["TP","FP","FN"]){
    check(hasColor("linear",kind),"visible "+kind);el(kind).click();
    check(!hasColor("linear",kind),"hidden "+kind);el(kind).click();
   }
   el("rejected").click();check(hasColor("linear","rejected"),"rejected sites");el("rejected").click();el("markers").click();
   el("weak").click();check(+el("size").value===72&&+el("toprow").value===current.crop[0]&&+el("left").value===current.crop[1],"weak crop");
   el("toprow").value=184;el("left").value=184;input("left");
   const corner=el("fixed").getContext("2d").getImageData(511,511,1,1).data[0];
   check(corner===Math.round(255*planes.fixed[65535]),"pan to corner");el("full").click();
   el("white").value=globalWhite*.001;input("white");
   check(parseInt(el("clip").textContent)>0,"clipping");el("exposure").value=3;input("exposure");
   el("reset").click();check(+el("white").value===globalWhite&&parseInt(el("clip").textContent)===0,"reset");
   el("ring").click();
   for(const radius of [0,96,182]){
    el("radius").value=radius;input("radius");const rr=el("radial").rows;
    ["TP","FP","FN"].forEach((kind,j)=>{
      check(+rr[0].cells[j+1].textContent + +rr[1].cells[j+1].textContent===current.counts[kind],"ring conservation");
      const outer=radius===96?current.outer96[kind]:radius===0?current.counts[kind]:0;
      check(+rr[1].cells[j+1].textContent===outer,"ring boundary and counts");
    });
    if(radius===96)for(const [j,key] of [[6,"strength"],[7,"intensity"]])
     check(rr[1].cells[j].textContent===(100*current.outer96[key]).toFixed(2)+"%","ring share "+key);
   }
   el("ring").click();
  }
  document.title="PASS-six-frames";
 }catch(e){document.title="FAIL-"+e.message;}
})()
