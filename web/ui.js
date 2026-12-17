import { normalizeText, splitSentences, words } from "./frontend.js";

const el = id => document.getElementById(id);
const entry = el("entry"), audio = el("audio"), main = el("main"), seek = el("seek");
const voice = () => document.querySelector('[name="voice"]:checked').value;
const input = () => ({text:entry.value.trim(),voice:voice(),style:el("style").value});
const statusText = (s="", error=false) => {el("status").textContent=s; el("status").classList.toggle("error",error);};
let examples=[], current=null, request=null, revision=0, toastTimer, frame;
const cache = new Map();
// The voice runs in a worker, on this device (worker.js).
const worker = new Worker("worker.js", {type:"module"});
const jobs = new Map();
let ready = null, nextId = 1;
const MB = n => Math.round(n/1e6);
worker.onmessage = ({data}) => {
  if (data.type === "ready") {ready = data; el("deviceNote").textContent = data.backend === "webgpu"
    ? "Running on this device’s GPU (WebGPU)."
    : "Running on this device’s CPU (no WebGPU): slower, with 16 instead of 32 refinement steps.";
    if (data.backend !== "webgpu" && !self.crossOriginIsolated && self !== top) {
      // Inside Hugging Face's frame the CPU path gets one thread; in its own tab it gets several.
      const a = document.createElement("a");
      a.href = location.href; a.target = "_blank"; a.rel = "noopener"; a.textContent = " Open the app in its own tab to make it faster.";
      el("deviceNote").append(a);
    }}
  const job = data.id != null ? jobs.get(data.id) : [...jobs.values()][0];
  if (data.type === "progress" && job) job.progress(data);
  else if (data.type === "audio" && job) {jobs.delete(data.id); job.resolve(data.wav)}
  else if (data.type === "error") {
    if (job) {jobs.delete(job.id); job.reject(Error(data.message))}
    else console.warn(data.message);
  }
};
worker.onerror = e => {for (const job of jobs.values()) job.reject(Error("The voice could not start in this browser."));jobs.clear()};
function synthesize(body, progress, signal){
  return new Promise((resolve, reject) => {
    const id = nextId++;
    jobs.set(id, {id, resolve, reject, progress});
    signal.addEventListener("abort", () => {worker.postMessage({type:"cancel", id});jobs.delete(id);
      reject(new DOMException("Cancelled", "AbortError"))});
    worker.postMessage({type:"speak", id, ...body});
  });
}
function validate({text}){
  if (!text || text.length > 120 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f]/.test(text)) return "Enter up to 120 characters.";
  const norm = normalizeText(text), ws = words(norm);
  if (norm.unknown.size || !ws.length) return "Use Meitei Mayek letters or numbers. Try the keyboard or pick an example.";
  if (ws.reduce((a, w) => a + Array.from(w).length, 0) > 120 || ws.length > 25 || splitSentences(norm).length > 3)
    return "Try a shorter passage with fewer sentences or numbers.";
  return null;
}
function toast(s){
  clearTimeout(toastTimer); el("toast").hidden=false; el("toast").textContent=s;
  toastTimer=setTimeout(()=>el("toast").hidden=true,2400);
}
function controls(){
  let ready=!!current, loading=!!request, playing=!audio.paused && !audio.ended;
  main.disabled=(!loading && !entry.value.trim());
  main.classList.toggle("busy",loading);
  main.querySelector("use").setAttribute("href",loading?"":playing?"#pause":ready?"#play":"#wave");
  main.querySelector("span").textContent=loading?"Cancel":playing?"Pause":ready?"Play":"Create speech";
  el("download").disabled=!ready;
  el("track").hidden=!ready;
  el("clear").textContent=entry.value?"Clear":"Paste";
  el("count").textContent=entry.value.length+" / 120";
}
function stamp(x){return Math.floor(x/60)+":"+String(Math.floor(x%60)).padStart(2,"0")}
const canvas=el("bars"), ctx=canvas.getContext("2d");
function draw(){
  if(!current)return;
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(3,devicePixelRatio||1);
  if(!w)return;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
    canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  }
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const progress=audio.ended?1:Math.min(1,audio.currentTime/current.duration);
  const peaks=current.peaks, n=Math.floor(w/4.6), gap=w/n;
  ctx.lineCap="round";ctx.lineWidth=Math.min(3,gap*.65);
  ctx.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--tint").trim();
  for(let k=0;k<n;k++){
    const a=Math.floor(k*peaks.length/n),b=Math.floor((k+1)*peaks.length/n);
    let size=0;
    for(let j=a;j<b;j++)size=Math.max(size,peaks[j]);
    const x=(k+.5)*gap, y=Math.max(.45,Math.pow(size,.72)*(h-5)/2);
    ctx.globalAlpha=progress===0||k/n<progress?1:.28;
    ctx.beginPath();ctx.moveTo(x,h/2-y);ctx.lineTo(x,h/2+y);ctx.stroke();
  }
  seek.value=progress*1000;
  seek.setAttribute("aria-valuetext",stamp(audio.currentTime)+" of "+stamp(current.duration));
  el("time").textContent=stamp(audio.currentTime); el("duration").textContent=stamp(current.duration);
}
function tick(){draw();if(!audio.paused)frame=requestAnimationFrame(tick)}
audio.onplay=()=>{controls();cancelAnimationFrame(frame);tick()};
audio.onpause=audio.onended=()=>{controls();cancelAnimationFrame(frame);draw()};
seek.oninput=()=>{if(current){audio.currentTime=Number(seek.value)*current.duration/1000;draw()}};
new ResizeObserver(draw).observe(canvas);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",draw);
function speed(){
  audio.playbackRate=Number(el("rate").value);
  el("rateLabel").textContent=audio.playbackRate+"×";
}
el("rate").onchange=speed;
audio.onloadedmetadata=speed;
function clip(buffer){
  // Both the precomputed and generated files are 24 kHz mono PCM16 WAV.
  const bytes=new DataView(buffer);
  if(buffer.byteLength<46||bytes.getUint32(0)!==0x52494646||bytes.getUint32(24,true)!==24000)throw Error("Audio unavailable. Please try again.");
  let off=12;
  while(off+8<buffer.byteLength && bytes.getUint32(off)!==0x64617461){
    const size=bytes.getUint32(off+4,true); off+=8+size+(size&1);
  }
  if(off+8>=buffer.byteLength)throw Error("The audio file is incomplete.");
  const samples=new Int16Array(buffer,off+8);
  const peaks=new Float32Array(600);
  let max=1;
  for(let i=0;i<samples.length;i++){
    const k=Math.floor(i*peaks.length/samples.length),v=Math.abs(samples[i]);
    peaks[k]=Math.max(peaks[k],v); max=Math.max(max,v);
  }
  return {peaks:peaks.map(x=>x/max),duration:samples.length/24000,blob:new Blob([buffer],{type:"audio/wav"})};
}
function reset(){
  revision++;
  request?.abort();request=null;
  audio.pause();audio.removeAttribute("src");audio.load();
  if(current)URL.revokeObjectURL(current.url);
  current=null;statusText();controls();
}
function mount(data){
  current={...data,url:URL.createObjectURL(data.blob)};
  audio.src=current.url; audio.load();speed(); controls(); draw();
}
function refresh(){
  reset();
  const data=input(), key=JSON.stringify(data), i=examples.indexOf(data.text);
  if(cache.has(key))mount(cache.get(key));
  else if(i>=0 && data.style==="NEWS")loadClip("samples/"+i+"-"+data.voice+".wav",data);
  else if(data.text && !/[ꯀ-ꯢꫠ-ꫯ0-9꯰-꯹]/u.test(data.text))statusText("Use Meitei Mayek or numbers. Tap the keyboard to type.",true);
}
async function play(){
  const active=current;
  try{if(audio.ended)audio.currentTime=0;speed();await audio.play()}
  catch{if(active===current)statusText("Audio ready. Tap Play to listen.")}
}
async function loadClip(url,body,generate=false){
  const id=revision, controller=new AbortController();
  request=controller;controls();
  if(generate)statusText(ready?"Creating speech…":"Starting the voice…");
  try{
    let buffer;
    if(generate){
      const problem=validate(body);
      if(problem)throw Error(problem);
      buffer=await synthesize(body,p=>{
        if(id!==revision)return;
        if(p.phase==="download")statusText("Downloading the voice, once: "+MB(p.loaded)+" of "+MB(p.total)+" MB");
        else if(p.phase==="init")statusText("Starting the voice…");
        else if(p.phase==="speak")statusText("Creating speech… "+Math.min(99,Math.round(100*p.fraction))+"%");
      },controller.signal);
    }else{
      const r=await fetch(url,{signal:controller.signal});
      if(!r.ok)throw Error("Example unavailable.");
      buffer=await r.arrayBuffer();
    }
    const data=clip(buffer);
    if(id!==revision)return;
    if(cache.size>=8)cache.delete(cache.keys().next().value);
    cache.set(JSON.stringify(body),data);
    request=null;statusText();mount(data);
    if(generate)await play();
  }catch(e){
    if(id!==revision||e.name==="AbortError"||!generate)return;   // no pre-made clip: Create speech makes it
    statusText(e.message||"Try again.",true);
  }finally{if(id===revision){request=null;controls()}}
}
main.onclick=()=>{
  if(request){reset();return}
  if(current){statusText();if(audio.paused)play();else audio.pause();return}
  entry.blur(); keyboard(false);loadClip(null,input(),true);
};
el("download").onclick=async()=>{
  if(!current)return;
  const name="MeiteiLon-"+voice()+".wav";
  const file=new File([current.blob],name,{type:"audio/wav"});
  if(navigator.canShare?.({files:[file]})&&matchMedia("(pointer:coarse)").matches){
    try{await navigator.share({files:[file],title:"MeiteiLon"});return}catch(e){if(e.name==="AbortError")return}
  }
  const a=document.createElement("a");a.href=current.url;a.download=name;document.body.append(a);a.click();a.remove();
};
el("shareBtn").onclick=async()=>{
  const url=location.href.split("#")[0];
  try{
    if(navigator.share)await navigator.share({title:"MeiteiLon",url});
    else{await navigator.clipboard.writeText(url);toast("Link copied")}
  }catch(e){if(e.name!=="AbortError")prompt("Copy this link",url)}
};
function setText(s){
  entry.value=s.slice(0,120);entry.setSelectionRange(entry.value.length,entry.value.length);entry.scrollTop=0;
  if(s.length>120)toast("Only the first 120 characters fit");
  refresh();
}
entry.oninput=refresh;
el("clear").onclick=async()=>{
  if(entry.value){setText("");entry.focus();return}
  try{setText(await navigator.clipboard.readText())}
  catch{entry.focus();toast("Press and hold in the text field to paste")}
};
for(const node of document.querySelectorAll(".settings input, #style"))node.onchange=refresh;
const dialog=el("sheet");
function sheet(about){
  el("sheetTitle").textContent=about?"About MeiteiLon":"Examples";
  el("details").hidden=!about; el("options").hidden=about;
  if(!about){
    el("options").replaceChildren();
    for(const s of examples){
      const b=document.createElement("button");b.textContent=s;b.lang="mni-Mtei";
      if(s===entry.value)b.insertAdjacentHTML("beforeend",'<svg><use href="#check"/></svg>');
      b.onclick=()=>{dialog.close();el("style").value="NEWS";setText(s)};
      el("options").append(b);
    }
  }
  dialog.showModal();
}
el("examples").onclick=()=>sheet(false);
el("about").onclick=()=>sheet(true);
el("close").onclick=()=>dialog.close();
dialog.onclick=e=>{
  if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientY<r.top||e.clientY>r.bottom||e.clientX<r.left||e.clientX>r.right)dialog.close()}};
function keyboard(open){
  el("keypad").hidden=!open;el("keys").setAttribute("aria-expanded",String(open));
  entry.inputMode=open?"none":"text";
  if(open){entry.focus({preventScroll:true});el("keypad").scrollIntoView({block:"nearest"})}
}
el("keys").onclick=()=>keyboard(el("keypad").hidden);
function keys(numbers=false){
  el("keypad").replaceChildren();
  const letters=Array.from({length:45},(_,i)=>String.fromCodePoint(0xabc0+i)).filter(c=>c!=="꯫").concat("꯭");
  const chars=numbers?Array.from("꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹!?.,()-:"):letters;
  for(const s of [...chars,numbers?"ABC":"123","꯫","Space","⌫","Done"]){
    const b=document.createElement("button");
    b.textContent=s==="ABC"?"ꯀꯁꯂ":/[ꯣ-ꯪ꯬꯭]/u.test(s)?"◌"+s:s;
    if(s.length>1||s==="⌫")b.className="util"+(s==="Space"?" space":"");
    if(s==="⌫")b.style.gridColumn="span 1";
    if(s==="⌫")b.setAttribute("aria-label","Delete");
    b.onmousedown=e=>e.preventDefault();
    b.onclick=()=>{
      if(s==="Done"){entry.blur();keyboard(false);return}
      if(s==="123"||s==="ABC"){keys(!numbers);return}
      let a=entry.selectionStart,z=entry.selectionEnd;
      if(s==="⌫"&&a===z)a=Math.max(0,a-1);
      const add=s==="Space"?" ":s==="⌫"?"":s;
      if(entry.value.length+add.length-(z-a)>120){toast("120 character limit");return}
      entry.focus({preventScroll:true}); entry.setRangeText(add,a,z,"end");refresh();
    };
    el("keypad").append(b);
  }
}
keys();controls();
fetch("examples.json").then(r=>r.json()).then(list=>{examples=list;refresh()})
 .catch(()=>{el("examples").hidden=true;refresh()});
fetch("site.json").then(r=>r.json()).then(s=>{if(s.model_mb)el("modelSize").textContent=s.model_mb+" MB"}).catch(()=>{});
// If this browser already keeps the voice, start it now so the first clip is quick.
worker.addEventListener("message",({data})=>{if(data.type==="cached"&&data.cached)worker.postMessage({type:"load"})});
worker.postMessage({type:"cached"});
