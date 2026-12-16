const $=id=>document.getElementById(id);let rows=[];const colors={s1:'#7df0a5',s2:'#63d6d0',s3:'#f4c76b',s4:'#b8a1ff',danger:'#ff7e78'};
const hasValue=v=>v!=null && v!=='' && Number.isFinite(Number(v));
const number=(v,d=3)=>hasValue(v)?Number(v).toFixed(d):'—';
const pct=v=>hasValue(v)?`${(100*Number(v)).toFixed(1)}%`:'—';
function segments(points){const out=[];let part=[];for(const p of points){if(p.v===null||!Number.isFinite(p.v)){if(part.length)out.push(part);part=[]}else part.push(p)}if(part.length)out.push(part);return out}
function chart(id,series,{min=null,max=null,percent=false}={}){const el=$(id);if(!rows.length){el.innerHTML='<div class="empty">Waiting for the first metrics row</div>';return}const w=720,h=250,p={l:48,r:15,t:14,b:28};const all=series.flatMap(s=>rows.map((r,i)=>({i,v:r[s.key]==null?null:Number(r[s.key])}))).filter(x=>Number.isFinite(x.v));if(!all.length){el.innerHTML='<div class="empty">No values recorded yet</div>';return}let lo=min??Math.min(...all.map(x=>x.v)),hi=max??Math.max(...all.map(x=>x.v));if(lo===hi){lo-=.5;hi+=.5}const pad=(hi-lo)*.08;lo=min??lo-pad;hi=max??hi+pad;const x=i=>p.l+(rows.length===1?.5:i/(rows.length-1))*(w-p.l-p.r);const y=v=>p.t+(hi-v)/(hi-lo)*(h-p.t-p.b);let svg=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Training metrics chart">`;for(let j=0;j<5;j++){const yy=p.t+j*(h-p.t-p.b)/4,val=hi-j*(hi-lo)/4;svg+=`<line class="grid-line" x1="${p.l}" y1="${yy}" x2="${w-p.r}" y2="${yy}"/><text class="axis-label" x="${p.l-7}" y="${yy+3}" text-anchor="end">${percent?pct(val):number(val,2)}</text>`}const first=rows[0]?.step??0,last=rows.at(-1)?.step??0;svg+=`<text class="axis-label" x="${p.l}" y="${h-5}">${first}</text><text class="axis-label" x="${w-p.r}" y="${h-5}" text-anchor="end">${last}</text>`;for(const s of series){const pts=rows.map((r,i)=>({i,v:r[s.key]==null?null:Number(r[s.key])}));for(const seg of segments(pts)){const d=seg.map((q,j)=>`${j?'L':'M'}${x(q.i).toFixed(1)},${y(q.v).toFixed(1)}`).join(' ');svg+=`<path class="chart-line" stroke="${colors[s.color]}" d="${d}"/>`;if(seg.length<40)for(const q of seg)svg+=`<circle class="chart-dot" fill="${colors[s.color]}" cx="${x(q.i)}" cy="${y(q.v)}" r="3"><title>step ${rows[q.i].step}: ${q.v}</title></circle>`}}svg+='</svg>';el.innerHTML=svg}
function render(){const r=rows.at(-1);if(!r)return;$('step').textContent=r.step??'—';$('adapter').textContent=r.adapter||'No checkpoint name';$('reward').textContent=number(r.mean_reward);$('train-pass').textContent=pct(r.pass_at_1);const evalRows=rows.filter(x=>x.eval_pass_at_1!=null),ev=evalRows.at(-1);$('dev-pass').textContent=ev?pct(ev.eval_pass_at_1):'—';$('dev-note').textContent=ev?`${ev.eval_n||0} fixed questions · step ${ev.step}`:'Awaiting fixed dev evaluation';chart('performance-chart',[{key:'pass_at_1',color:'s1'},{key:'eval_pass_at_1',color:'s2'},{key:'mean_reward',color:'s3'}],{min:0,max:1.2});const opt=$('optimization-select').value;chart('optimization-chart',[{key:opt,color:'s2'}]);chart('behavior-chart',[{key:'format_valid',color:'s1'},{key:'gave_up',color:'danger'},{key:'voided',color:'s4'}],{min:0,max:1,percent:true});chart('curriculum-chart',[
  {key:'curriculum_active',color:'s2'},
  {key:'curriculum_hard',color:'s3'},
  {key:'curriculum_easy',color:'s4'}
],{min:0});
const replayed=rows.reduce((sum,row)=>sum+(row.replay_questions??0),0);
const recovered=rows.reduce((sum,row)=>sum+(row.replay_reactivated??0),0);
$('replay-note').textContent=r.replay_questions==null?'':`${r.curriculum_hard_due} hard questions due · ${replayed} replayed · ${recovered} reactivated`;
chart('time-chart',[{key:'rollout_seconds',color:'s3'},{key:'train_seconds',color:'s4'}],{min:0});$('recent').innerHTML=rows.slice(-10).reverse().map(x=>`<tr><td>${x.step}</td><td>${number(x.mean_reward)}</td><td>${pct(x.pass_at_1)}</td><td>${pct(x.eval_pass_at_1)}</td><td>${number(x.loss)}</td><td>${number(x.kl,4)}</td><td>${pct(x.clip_fraction)}</td><td>${pct(x.format_valid)}</td><td>${x.curriculum_active??'—'}</td></tr>`).join('')}
function pipeline(data) {
  if (!data.pipeline) return;
  $('pipeline').hidden=false;
  $('phase').textContent=data.phase;
  $('detail').textContent=data.detail;
  $('heartbeat').textContent='更新于 '+data.updated+' · '+data.disk;
  const stages=$('milestones');
  stages.replaceChildren();
  for(const [name,status] of Object.entries(data.stages)) {
    const item=document.createElement('span');
    item.textContent=name;
    item.className=status;
    stages.append(item);
  }
  const scores=$('scores');
  scores.replaceChildren();
  for(const [key,name] of Object.entries({base:'基模',grpo:'GRPO-500',sft:'SFT',gigpo:'GiGPO'})) {
    const s=data.scores[key], card=document.createElement('article');
    const label=document.createElement('p'), value=document.createElement('strong'), note=document.createElement('small');
    label.textContent=name+' · Test pass@1'+(key==='gigpo'?' · 目标 43.1%':'');
    value.textContent=s?.status==='complete'?pct(s['pass@1']):'—';
    note.textContent=s?`${s.completed} / ${s.expected} 题 · ${s.errors} 异常 · 格式 ${pct(s.format_valid)}`:'等待评测';
    card.append(label,value,note);
    scores.append(card);
  }
  const f=data.sft;
  $('sft-progress').textContent=(f?`SFT · ${f.step} / ${f.total} 更新 · loss ${number(f.loss,4)}`:'SFT · 等待训练')+
    `　 GiGPO · ${data.rounds} / 500 轮`;
}
async function load(){try{const [m,s]=await Promise.all([fetch('/api/metrics',{cache:'no-store'}).then(r=>r.json()),fetch('/api/status',{cache:'no-store'}).then(r=>r.json())]);rows=m.rows||[];pipeline(s);$('source').textContent=m.source||'';$('status').classList.toggle('live',s.pipeline?s.state!=='failed':rows.length>0);$('status').lastChild.textContent=s.pipeline?' '+s.state:rows.length?` ${s.state||'live'} · ${rows.length} steps`:' Waiting for metrics';$('error').textContent='';render()}catch(e){$('error').textContent=`Dashboard refresh failed: ${e.message}`}}
$('refresh').addEventListener('click',load);$('optimization-select').addEventListener('change',render);load();setInterval(load,5000);
