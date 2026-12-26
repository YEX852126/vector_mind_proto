#pragma once

// Inline WebUI page (dark theme, no CDN, no external deps).
// Served only when --webui is on; read-only local view of running state.
inline const char* kWebuiPageHtml = R"HTML(<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vector_mind live</title>
<style>
:root{--bg:#111418;--panel:#181c22;--line:#2a3038;--fg:#dde3ea;--dim:#8a94a0;--a:#4aa3ff;--b:#ffb454;--c:#ff5fa2;--d:#5fe08a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
header{position:sticky;top:0;z-index:5;background:#141920;border-bottom:1px solid var(--line);padding:8px 12px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header .kv{display:flex;gap:4px;align-items:baseline}
header .k{color:var(--dim)}
header .v{color:var(--fg);font-weight:600}
button{background:#243040;color:var(--fg);border:1px solid #3a4758;border-radius:4px;padding:4px 10px;cursor:pointer;font:inherit}
button:hover{background:#2c3a4e}
#conn{font-weight:600}
.ok{color:var(--d)} .bad{color:#ff6b6b}
main{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:12px;padding:12px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px}
.panel h3{margin:0 0 6px;font-size:12px;color:var(--dim);font-weight:600}
canvas{display:block;width:100%;background:#12161b;border-radius:4px}
#chart{height:190px}
.legend{display:flex;gap:12px;margin-top:6px;color:var(--dim);font-size:12px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.emo-row{display:flex;align-items:center;gap:6px;height:20px}
.emo-name{width:42px;color:var(--dim);text-align:right}
.emo-bar{position:relative;flex:1;height:14px;background:#12161b;border-radius:2px}
.emo-bar .zero{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#3a4758}
.emo-bar .fill{position:absolute;top:2px;bottom:2px}
.emo-bar .fill.pos{left:50%;background:var(--a)}
.emo-bar .fill.neg{right:50%;background:var(--c)}
.emo-val{width:58px;color:var(--dim);font-size:11px}
.bars{display:flex;flex-direction:column;gap:2px}
.bar{display:flex;align-items:center;gap:6px;cursor:pointer;padding:1px 2px;border-radius:3px}
.bar:hover{background:#222a34}
.bar .idx{width:46px;color:var(--dim);text-align:right}
.bar .track{flex:1;height:12px;background:#12161b;border-radius:2px;overflow:hidden}
.bar .fill{height:100%;background:var(--a)}
.bar .act{width:52px;color:var(--dim);font-size:11px}
.bar.out .fill{background:var(--b)}
.bar.sel{background:#2a3646}
#unitWrap canvas{height:180px}
#recent div{padding:1px 0;color:var(--dim)}
#recent b{color:var(--fg);font-weight:500}
#tooltip{position:fixed;pointer-events:none;background:#0d1116;border:1px solid #3a4758;border-radius:4px;padding:4px 6px;font-size:12px;display:none;z-index:10;white-space:nowrap}
@media(max-width:820px){main{grid-template-columns:1fr}}
</style></head>
<body>
<header>
  <span class="kv"><span class="k">tick</span><span class="v" id="s-tick">-</span></span>
  <span class="kv"><span class="k">token</span><span class="v" id="s-token">-</span></span>
  <span class="kv"><span class="k">inner_act</span><span class="v" id="s-inner">-</span></span>
  <span class="kv"><span class="k">energy</span><span class="v" id="s-energy">-</span></span>
  <span class="kv"><span class="k">need</span><span class="v" id="s-need">-</span></span>
  <span class="kv"><span class="k">e_ma</span><span class="v" id="s-ema">-</span></span>
  <span class="kv"><span class="k">conn</span><span class="v" id="conn">connecting</span></span>
  <button id="pauseBtn" onclick="togglePause()">pause</button>
</header>
<main>
  <section class="panel" style="grid-column:1">
    <h3>curves</h3>
    <canvas id="chart"></canvas>
    <div class="legend">
      <span><i style="background:var(--a)"></i>inner_act</span>
      <span><i style="background:var(--b)"></i>energy</span>
      <span><i style="background:var(--c)"></i>need</span>
      <span><i style="background:var(--d)"></i>e_ma</span>
    </div>
  </section>
  <section class="panel" style="grid-column:2">
    <h3>emo (proj)</h3>
    <div id="emo"></div>
  </section>
  <section class="panel" style="grid-column:1">
    <h3>top-20 inner units</h3>
    <div class="bars" id="topInner"></div>
  </section>
  <section class="panel" style="grid-column:2">
    <h3>out top-8</h3>
    <div class="bars" id="topOut"></div>
    <h3 style="margin-top:10px">hist (16 bins)</h3>
    <canvas id="hist" style="height:90px"></canvas>
  </section>
  <section class="panel" style="grid-column:1">
    <h3>recent input</h3>
    <div id="recent"></div>
  </section>
  <section class="panel" style="grid-column:2">
    <h3>unit vector</h3>
    <div style="display:flex;gap:6px;margin-bottom:6px">
      <input id="uid" value="0" size="6" style="background:#12161b;color:var(--fg);border:1px solid #3a4758;border-radius:3px;padding:2px 4px">
      <button onclick="loadUnit()">look</button>
      <span class="legend" style="margin:0"><span><i style="background:var(--a)"></i>v</span><span><i style="background:var(--c)"></i>base</span></span>
    </div>
    <div id="unitWrap"><canvas id="unit"></canvas></div>
    <div id="unitInfo" style="color:var(--dim);font-size:12px"></div>
  </section>
</main>
<div id="tooltip"></div>
<script>
let lastTick=0, buf=[], paused=false, hoverIdx=-1, selUnit=-1;
const $=id=>document.getElementById(id);
async function api(path, opt){ const r=await fetch(path,opt); if(!r.ok) throw new Error(path); return r.json(); }
async function tick(){
  try{
    const a=await api('/api/state?since='+lastTick);
    for(const x of a){ buf.push(x); if(x.tick>lastTick) lastTick=x.tick; }
    if(buf.length>600) buf=buf.slice(-600);
    $('conn').textContent='online'; $('conn').className='ok';
    draw();
  }catch(e){
    $('conn').textContent='offline'; $('conn').className='bad';
  }
}
async function togglePause(){
  paused=!paused;
  try{ await api(paused?'/api/pause':'/api/resume',{method:'POST'}); }catch(e){}
  $('pauseBtn').textContent=paused?'resume':'pause';
  $('pauseBtn').style.background=paused?'#5a2a2a':'#243040';
}
function fit(c){
  const dpr=window.devicePixelRatio||1, r=c.getBoundingClientRect();
  c.width=Math.max(1,Math.floor(r.width*dpr)); c.height=Math.max(1,Math.floor(r.height*dpr));
  const g=c.getContext('2d'); g.setTransform(dpr,0,0,dpr,0,0);
  return {g,w:r.width,h:r.height};
}
function drawCurves(){
  const c=$('chart'), {g,w,h}=fit(c);
  const padL=44,padR=8,padT=8,padB=18, iw=w-padL-padR, ih=h-padT-padB;
  g.clearRect(0,0,w,h);
  const keys=['inner_act_sum','energy','need','e_ma'];
  const cols=['#4aa3ff','#ffb454','#ff5fa2','#5fe08a'];
  let max=1e-9; for(const b of buf) for(const k of keys) max=Math.max(max,Math.abs(b[k]||0));
  g.strokeStyle='#2a3038'; g.fillStyle='#8a94a0'; g.font='10px monospace'; g.lineWidth=1;
  for(let i=0;i<=4;i++){ const y=padT+ih*i/4, val=max*(1-i/4);
    g.beginPath(); g.moveTo(padL,y); g.lineTo(padL+iw,y); g.stroke();
    g.fillText(val.toFixed(2),2,y+3);
  }
  keys.forEach((k,ki)=>{
    g.strokeStyle=cols[ki]; g.lineWidth=1.5; g.beginPath();
    buf.forEach((b,j)=>{ const x=padL+(buf.length<=1?0:iw*j/(buf.length-1));
      const y=padT+ih-(b[k]||0)/max*ih; if(j) g.lineTo(x,y); else g.moveTo(x,y); });
    g.stroke();
  });
  if(hoverIdx>=0 && hoverIdx<buf.length){
    const b=buf[hoverIdx], x=padL+(buf.length<=1?0:iw*hoverIdx/(buf.length-1));
    g.strokeStyle='#556'; g.beginPath(); g.moveTo(x,padT); g.lineTo(x,padT+ih); g.stroke();
    const tt=$('tooltip'); tt.style.display='block';
    tt.style.left=Math.min(window.innerWidth-180, x+12)+'px'; tt.style.top='70px';
    tt.innerHTML='tick '+b.tick+'<br>inner_act '+b.inner_act_sum.toFixed(3)+
      '<br>energy '+b.energy.toFixed(3)+'<br>need '+(b.need||0).toFixed(4)+'<br>e_ma '+(b.e_ma||0).toFixed(5);
  } else { $('tooltip').style.display='none'; }
}
function drawEmo(){
  const b=buf[buf.length-1]; const el=$('emo'); if(!b) return;
  const max=Math.max(1e-9,...(b.emo||[]).map(x=>Math.abs(x.proj)));
  el.innerHTML='';
  for(const e of (b.emo||[])){
    const row=document.createElement('div'); row.className='emo-row';
    const pct=Math.abs(e.proj)/max*50;
    row.innerHTML='<span class="emo-name">'+e.name+'</span><div class="emo-bar"><span class="zero"></span>'+
      '<span class="fill '+(e.proj>=0?'pos':'neg')+'" style="width:'+pct+'%"></span></div>'+
      '<span class="emo-val">'+e.proj.toFixed(3)+'</span>';
    el.appendChild(row);
  }
}
function drawTopList(){
  const b=buf[buf.length-1]; if(!b) return;
  const build=(el,items,cls,click)=>{
    el.innerHTML='';
    const max=Math.max(1e-9,...items.map(x=>x.act));
    for(const u of items){
      const d=document.createElement('div'); d.className='bar '+cls+(u.idx===selUnit?' sel':'');
      d.innerHTML='<span class="idx">'+u.idx+'</span><div class="track"><div class="fill" style="width:'+(u.act/max*100)+'%"></div></div><span class="act">'+u.act.toFixed(3)+'</span>';
      if(click) d.onclick=()=>{ selUnit=u.idx; $('uid').value=u.idx; loadUnit(); drawTopList(); };
      el.appendChild(d);
    }
  };
  build($('topInner'), b.top_inner||[], '', true);
  build($('topOut'), b.top_out||[], 'out', false);
}
function drawHist(){
  const b=buf[buf.length-1]; if(!b) return;
  const c=$('hist'), {g,w,h}=fit(c); g.clearRect(0,0,w,h);
  const hist=b.hist||[]; const max=Math.max(1,...hist);
  const bw=w/Math.max(1,hist.length);
  g.fillStyle='#4aa3ff';
  hist.forEach((v,i)=>{ const bh=(v/max)*(h-14); g.fillRect(i*bw+1, h-bh, bw-2, bh); });
  g.fillStyle='#8a94a0'; g.font='9px monospace';
  g.fillText('0',1,h-2); g.fillText('act bins',w-52,h-2);
}
function drawRecent(){
  const el=$('recent'); el.innerHTML='';
  const rows=[];
  for(let i=buf.length-1;i>=0 && rows.length<12;i--){ const b=buf[i];
    if(rows.length===0 || rows[rows.length-1].tick!==b.tick) rows.push(b);
  }
  for(const b of rows.slice(0,8)){
    const d=document.createElement('div');
    d.innerHTML='<b>'+b.token+'</b> tick '+b.tick+' inner_act '+b.inner_act_sum.toFixed(3)+' need '+(b.need||0).toFixed(3);
    el.appendChild(d);
  }
}
function draw(){ drawCurves(); drawEmo(); drawTopList(); drawHist(); drawRecent(); }
async function loadUnit(){
  const id=parseInt($('uid').value,10)||0;
  try{
    const u=await api('/api/unit?id='+id);
    $('unitInfo').textContent='id '+u.id+' act '+u.act.toFixed(4)+' decay '+u.decay.toFixed(4)+' restore '+u.restore.toFixed(4);
    const c=$('unit'), {g,w,h}=fit(c); g.clearRect(0,0,w,h);
    const n=Math.min(u.v.length, u.base.length); const padL=4,padT=6;
    const bw=Math.max(2,(w-padL)/n);
    const max=Math.max(1e-9,...u.v.slice(0,n).map(Math.abs),...u.base.slice(0,n).map(Math.abs));
    for(let i=0;i<n;i++){
      const x=padL+i*bw;
      const vh=Math.abs(u.v[i])/max*(h/2-padT), bh=Math.abs(u.base[i])/max*(h/2-padT);
      g.fillStyle='#4aa3ff';
      if(u.v[i]>=0) g.fillRect(x, h/2-vh, bw*0.45, vh); else g.fillRect(x, h/2, bw*0.45, vh);
      g.fillStyle='#ff5fa2';
      if(u.base[i]>=0) g.fillRect(x+bw*0.45, h/2-bh, bw*0.45, bh); else g.fillRect(x+bw*0.45, h/2, bw*0.45, bh);
    }
    g.strokeStyle='#3a4758'; g.beginPath(); g.moveTo(0,h/2); g.lineTo(w,h/2); g.stroke();
  }catch(e){ $('unitInfo').textContent='load failed'; }
}
$('chart').addEventListener('mousemove',e=>{
  const r=e.currentTarget.getBoundingClientRect();
  const padL=44,padR=8, iw=r.width-padL-padR;
  const x=e.clientX-r.left-padL;
  hoverIdx=buf.length?Math.max(0,Math.min(buf.length-1,Math.round(x/iw*(buf.length-1)))):-1;
  drawCurves();
});
$('chart').addEventListener('mouseleave',()=>{ hoverIdx=-1; drawCurves(); });
window.addEventListener('resize',draw);
setInterval(tick,500); tick();
</script></body></html>)HTML";
