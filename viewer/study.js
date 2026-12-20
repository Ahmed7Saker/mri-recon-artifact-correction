'use strict';

function createStudy(state, tools) {
  const $ = id => document.getElementById(id);
  const show = (id, visible) => { $(id).hidden = !visible; };
  const cap = s => s[0].toUpperCase() + s.slice(1);
  const icons = {
    layers:'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
    pulse:'M2 12h5l3-9 4 18 3-9h5',
    brain:'M12 5a3 3 0 0 0-6 1 4 4 0 0 0-2 7 4 4 0 0 0 2 5 3 3 0 0 0 6 1V5a3 3 0 0 1 6 1 4 4 0 0 1 2 7 4 4 0 0 1-2 5 3 3 0 0 1-6 1 M8 10q4 0 4 4m4-4q-4 0-4-4M4 13h3m13 0h-3',
    seq:'M2 8h4V3h5v5h11M2 16h8l3-5 4 10 2-5h3',
    pen:'M4 16L17 3l4 4L8 20l-5 1z M14 6l4 4',
    present:'M2 4h20M4 4v12h16V4M12 16v3m-4 3 4-3 4 3',
    bars:'M3 21h18M5 17v-6m7 6V3m7 14V7',
    reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8',
    back:'M11 5l-7 7 7 7M4 12h16', left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',
    expand:'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',
    download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
    play:'M6 4v16l14-8z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',
    image:'M3 4h18v16H3zM3 17l6-7 5 6 3-3 4 4M16 8h.1',
    video:'M3 5h13v14H3zM16 10l6-4v12l-6-4',
    zoom:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6M7 10h6m-3-3v6',
    bulb:'M9 18c0-5-4-4-4-9a7 7 0 0 1 14 0c0 5-4 4-4 9zM10 21h4',
    cartesian:'M3 4h18M3 8h18M3 12h18M3 16h18M3 20h18',
    radial:'M2 12h20M12 2v20M5 5l14 14M5 19 19 5M3 8l18 8M3 16l18-8M8 3l8 18M8 21l8-18',
    spiral:'M12 12a2 2 0 1 0 4 0 4 4 0 1 0-8 0 6 6 0 1 0 12 0 8 8 0 1 0-16 0 10 10 0 0 0 10 10'
  };
  const icon = name => `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${icons[name]}" fill="${['play','pause'].includes(name)?'currentColor':'none'}"/></svg>`;
  document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
  $('logo').innerHTML = Array.from({length:9}, (_,i) =>
    `<path transform="rotate(${i*40})" d="M2 1C3-8 22-8 18 6S-8 26-18 8" />`).join('');

  const cases = [
    { id:'step1_reconstruction', title:'Image reconstruction', short:'Reconstruction', design:'spiral', imp:'none',
      pair:['recon','truth'], moving:'recon' },
    { id:'step2_b0', title:'B₀ off-resonance', short:'B₀ off-resonance', design:'spiral', imp:'b0',
      key:'peak_hz', label:'Peak field offset', levels:[200,100,50,0], format:v=>v+' Hz',
      pair:['uncorrected','corrected'], moving:'uncorrected' },
    { id:'step3_gradients', title:'Gradient delay & eddy currents', short:'Gradient errors', design:'radial', imp:'gradients',
      key:'level', label:'Gradient error', levels:['strong','moderate','mild','none'], format:cap,
      pair:['uncorrected','calibrated'], moving:'calibrated' },
    { id:'step4_motion', title:'Head motion', short:'Head motion', design:'cartesian', imp:'motion',
      key:'motion_mm_deg', label:'Motion amplitude', levels:[4,2,1,0], format:v=>v+' mm / '+v+'°',
      pair:['uncorrected','navigator'], moving:'navigator' }
  ];
  const labels = {
    recon:'Reconstruction', truth:'Ground truth', uncorrected:'Uncorrected', corrected:'Field map correction',
    calibrated:'Calibrated', navigator:'Navigator correction', ideal:'Ideal correction', b0_map:'Measured B₀',
    diff:'Error map', diff_c:'Calibrated error', diff_u:'Uncorrected error', diff_n:'Navigator error',
    'self-nav':'Self-navigation', 'data-only':'Data only', 'pipe-menon':'Pipe-Menon', fft:'IFFT',
    analytic:'Analytic', ramp:'Ramp', voronoi:'Voronoi'
  };
  const defaults = c => ({design:c.design, severity:c.levels?.[0], noise:'clean', smoothing:'none', dcf:'pipe-menon'});
  const options = cases.map(defaults);
  const designs = ['cartesian','radial','spiral'];
  const units = {cartesian:'lines',radial:'spokes',spiral:'interleaves'};
  let index = 0, data, frame = 0, timer, touring = false, presenting = false, request = 0, zoom = 1;
  const current = () => cases[index];
  const settings = () => options[index];
  const lookup = id => data.comparisons.find(x=>x.id===id);
  const dcf = () => settings().design === 'cartesian' ? 'fft' : settings().dcf;
  const imageIds = ['middle','right'];
  const number = i => String(i+1).padStart(2,'0');

  $('cases').innerHTML = cases.map((c,i)=>`<button><span>${number(i)}</span>${c.short}</button>`).join('');
  $('designs').innerHTML = designs.map(d=>`<button>${icon(d)}${cap(d)}</button>`).join('');
  [...$('cases').children].forEach((b,i)=>b.onclick=()=>openCase(i));
  [...$('designs').children].forEach((b,i)=>b.onclick=()=>{
    if (settings().design === designs[i]) return;
    Object.assign(settings(),{design:designs[i],dcf:'pipe-menon'});
    openCase(index);
  });

  function select(label,key,values,display=cap) {
    const wrap = document.createElement('label');
    wrap.textContent = label;
    const sel = document.createElement('select');
    values.forEach(v=>sel.add(new Option(display(v),v,false,v===settings()[key])));
    sel.onchange = () => {
      settings()[key] = values[sel.selectedIndex];
      openCase(index);
      $('step-filters').children[+wrap.dataset.order].querySelector('select').focus();
    };
    wrap.dataset.order = $('step-filters').children.length;
    wrap.append(sel);
    $('step-filters').append(wrap);
  }

  function setupControls() {
    const c = current(), s = settings();
    $('case-title').textContent = c.title;
    $('position').textContent = 'CASE ' + number(index) + ' / 04';
    $('step-filters').replaceChildren();
    if (c.key) select(c.label,'severity',c.levels,c.format);
    else if (s.design!=='cartesian') select('Density compensation','dcf',['pipe-menon','voronoi',s.design==='radial'?'ramp':'analytic'],v=>labels[v]);
    select('Receiver noise','noise',['clean','noisy'],v=>v==='clean'?'Clean':'Noisy · SNR 30');
    select('Smoothing','smoothing',['none','mild','hamming'],v=>v==='mild'?'Mild · Tukey':cap(v));
    [...$('designs').children].forEach((b,i)=>b.setAttribute('aria-pressed',designs[i]===s.design));
    $('protocol').textContent = protocol();
  }

  function protocol() {
    const c=current(), s=settings();
    return ['BrainWeb 05', 'Axial slice 64', '128 × 128', cap(s.design), c.key ? c.format(s.severity) : labels[dcf()],
      s.noise==='clean'?'Clean':'SNR 30',s.smoothing==='none'?'':cap(s.smoothing)+' smoothing'].filter(Boolean).join('  ·  ');
  }

  const presets = new Map();
  function loadScan(c,s) {
    const payload = {design:s.design,imperfection:c.imp,noise:s.noise,smoothing:s.smoothing,
      dcf:s.design==='cartesian'?'fft':s.dcf,
      peak_hz:c.imp==='b0'?s.severity:0,grad_level:c.imp==='gradients'?s.severity:'none',
      motion_amp:c.imp==='motion'?s.severity:0};
    const body=JSON.stringify(payload);
    if (presets.has(body)) return presets.get(body);
    const scan=fetch('/api/watch_scan',{method:'POST',headers:{'Content-Type':'application/json'},body})
      .then(res=>res.json()).then(result=>{
        if (result.error) throw new Error(result.error);
        return result;
      });
    if (JSON.stringify(s)===JSON.stringify(defaults(c))) {
      presets.set(body,scan);
      scan.catch(()=>presets.delete(body));
    }
    return scan;
  }

  async function openCase(i,auto=false) {
    if (!auto) pause();
    clearTimeout(timer);
    const token = ++request;
    index = i;
    const c = current(), s = settings();
    state.activeStep = c.id;
    $('summary').classList.remove('active');
    [...$('cases').children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
    show('overview',false);
    show('workspace',true);
    show('btn-rerun-step',true);
    document.querySelector('.settings').hidden=false;
    setupControls();
    if (state.results) renderAnalysis();
    data=null;
    setZoom(1);
    $('export').disabled = true;
    show('exports',false);
    $('stage').classList.add('loading');
    $('scan-status').textContent='Preparing '+s.design+' scan…';
    show('scores',false);
    show('finding',false);
    try {
      const scan = await loadScan(c,s);
      if (token !== request) return;
      data = scan;
      $('stage').classList.remove('loading');
      $('scan-status').textContent='';
      $('export').disabled=false;
      $('progress').max=data.frames.length-1;
      $('path-name').textContent=cap(data.design);
      $('path-key').innerHTML=(index>=2?'<i class="plan"></i>Planned':'')+'<i></i>Acquired<i class="gold"></i>Current';
      imageIds.forEach((id,j)=>{
        const sel=$(id);
        sel.replaceChildren(...data.comparisons.map(x=>new Option(labels[x.id],x.id)));
        sel.value=c.pair[j];
        sel.onchange=()=>{
          pause();
          const other=$(imageIds[1-j]);
          if (sel.value===other.value) other.value=sel.dataset.last;
          imageIds.forEach(k=>$(k).dataset.last=$(k).value);
          draw(data.frames.length-1);
        };
        sel.dataset.last=sel.value;
      });
      renderScores();
      draw(data.frames.length-1);
      if (auto && touring) play(true);
    } catch (err) {
      if (token!==request) return;
      pause();
      $('scan-status').textContent='Scan unavailable. '+err.message+' ';
      const retry = document.createElement('button');
      retry.className = 'btn';
      retry.textContent = 'Restore demo preset';
      retry.onclick = $('reset').onclick;
      $('scan-status').append(retry);
    }
  }

  function renderScores() {
    const c=current(), s=settings();
    const result=lookup(index===0?'recon':c.pair[1]).metrics;
    const before=lookup('uncorrected')?.metrics;
    const metrics=[
      ['Final NRMSE',result.nrmse_own_pct,'%', 'Normalized error against own truth · lower is better'],
      ['Final SSIM',result.ssim_own,'', 'Structural similarity · closer to 1 is better'],
      ['Final PSNR',result.psnr_own_db,'dB','Peak signal-to-noise ratio · higher is better'],
      ['Scan time',data.scan_s.toFixed(2),'s','Imaging time excluding dummy pulses'],
      ['Samples',data.n_samples.toLocaleString('en-US'),'','Imaging samples']
    ];
    $('scores').innerHTML=metrics.map(([label,n,unit,help])=>`<div title="${help}"><span>${label}</span><b>${n} <small>${unit}</small></b></div>`).join('');
    const baseline={
      cartesian:'Parallel lines cover a square in k-space. The inverse FFT reconstructs the image directly.',
      radial:'Spokes cross the center repeatedly. Density compensation reduces the weight of those oversampled points.',
      spiral:'Each interleave winds out from the center. Density compensation balances the densely sampled center and the outer turns.'
    };
    const text=[baseline[s.design],
      'The dual-echo field map estimates local frequency offsets. Compare the edges before and after correction.',
      'Gradient delays shift the sampled path. Calibration estimates where the scanner actually sampled.',
      'The orbital navigator estimates rotation and translation for each shot. Compare the ghosting around the head.'][index];
    $('insight').innerHTML = before
      ? `<strong>Final NRMSE &nbsp; ${before.nrmse_own_pct}% → ${result.nrmse_own_pct}%</strong> ${text}`
      : `<strong>${data.n_shots} ${units[s.design]} in ${data.scan_s.toFixed(2)} s</strong> ${text}`;
    show('scores',true);
    show('finding',true);
  }

  function draw(i) {
    if (!data) return;
    frame=i;
    const f=data.frames[i];
    $('shots').textContent='TR '+f.shots_done+' / '+data.n_shots;
    $('progress').value=i;
    $('progress').style.setProperty('--fill',100*i/(data.frames.length-1)+'%');
    const {ctx,w,h}=tools.hiDPI($('path'));
    drawTrajectory(ctx,w,h,data,f.shots_done);
    imageIds.forEach(id=>{
      const comp=lookup($(id).value);
      const moving = comp.id===current().moving && i<data.frames.length-1;
      const img=$(id+'-img');
      img.src=moving ? f.img : comp.img;
      img.alt=labels[comp.id];
      tools.attachZoom(img);
      const truth=data.design==='cartesian'?'Square':'Disk';
      $(id+'-info').textContent = moving ? 'TR '+f.shots_done+' · NRMSE '+f.nrmse_own_pct+'%' :
        comp.metrics ? 'Final NRMSE  '+comp.metrics.nrmse_own_pct+'%' :
        comp.id==='truth' ? truth+' reference · TE '+data.TE_ms+' ms' :
        comp.id==='b0_map' ? 'Field RMS error '+data.extra_info.field_map_rms_hz+' Hz' :
        (comp.id==='diff' && index===1?'Corrected':'Image')+' − truth · ±'+(index===0?10:20)+'%';
    });
  }

  function setZoom(n) {
    zoom=n;
    $('magnify').innerHTML=icon('zoom')+n+'×';
    imageIds.forEach(id=>{
      const img=$(id+'-img');
      img.style.transform='scale('+n+')';
      img.style.transformOrigin='center';
    });
  }
  imageIds.forEach(id=>{
    const img=$(id+'-img'), box=img.parentElement;
    box.parentElement.querySelector('.zoom').onclick=()=>img.click();
    box.onpointermove=e=>{
      if (zoom===1) return;
      const r=box.getBoundingClientRect(), side=Math.min(r.width,r.height);
      const pct=v=>Math.min(100,Math.max(0,50+100*v/side))+'%';
      const origin=pct(e.clientX-r.x-r.width/2)+' '+pct(e.clientY-r.y-r.height/2);
      imageIds.forEach(k=>$(k+'-img').style.transformOrigin=origin);
    };
  });
  $('magnify').onclick=()=>setZoom(zoom===4?1:zoom*2);

  function playerUI(playing) {
    $('play').innerHTML=icon(playing?'pause':'play');
    $('play').setAttribute('aria-label',playing?'Pause scan':'Play scan');
    $('tour').innerHTML=icon(touring?'pause':'play')+(touring?'Stop tour':'Play tour');
  }
  function pause() {
    clearTimeout(timer);
    timer=null;
    touring=false;
    playerUI(false);
  }
  function play(restart=false) {
    if (!data) return;
    clearTimeout(timer);
    if (!imageIds.some(id=>$(id).value===current().moving)) {
      const j=current().pair.indexOf(current().moving);
      const slot=$(imageIds[j]);
      slot.value=slot.dataset.last=current().moving;
    }
    if (restart || frame===data.frames.length-1) draw(0);
    playerUI(true);
    function tick() {
      if (frame===data.frames.length-1) {
        if (touring && index<cases.length-1) {
          timer=setTimeout(()=>openCase(index+1,true),4500);
        } else pause();
        return;
      }
      timer=setTimeout(()=>{ draw(frame+1); tick(); },5000/(data.frames.length-1)/+$('speed').value);
    }
    tick();
  }
  $('play').onclick=()=>timer?pause():play();
  $('restart').onclick=()=>{pause();play(true);};
  $('progress').oninput=e=>{pause();draw(+e.target.value);};
  $('reset').onclick=()=>{options[index]=defaults(current());openCase(index);};
  $('tour').onclick=()=>{
    if (touring) return pause();
    pause();
    touring=true;
    cases.forEach((c,i)=>options[i]=defaults(c));
    playerUI(true);
    openCase(0,true);
  };
  $('prev').onclick=()=>openCase((index+3)%4);
  $('next').onclick=()=>openCase((index+1)%4);
  function present(on) {
    pause();
    if (on && state.activeTab!=='steps') tools.switchTab('steps');
    if (on && !$('overview').hidden) openCase(index);
    presenting=on;
    // Resolve the four included scans before the next slide is needed.
    if (on) cases.forEach(c=>loadScan(c,defaults(c)).catch(()=>{}));
    document.body.classList.toggle('presenting',on);
    window.scrollTo(0,0);
    if (!on && document.fullscreenElement) document.exitFullscreen();
    resize();
  }
  $('present').onclick=()=>present(true);
  $('exit').onclick=()=>present(false);
  $('full').onclick=async()=>{
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  };
  if (!document.fullscreenEnabled) show('full',false);
  document.addEventListener('keydown',e=>{
    if (e.altKey||e.metaKey||e.ctrlKey||!$('lightbox').classList.contains('hidden')) return;
    if (state.activeTab!=='steps') return;
    if (e.key==='Escape') {
      if (!$('exports').hidden) show('exports',false);
      else if (presenting) present(false);
      return;
    }
    if (e.target.matches('select,input,textarea') || e.repeat) return;
    if (e.key.toLowerCase()==='p') present(!presenting);
    if (presenting && e.key.toLowerCase()==='f' && document.fullscreenEnabled) $('full').click();
    if (!$('overview').hidden) return;
    if (e.key==='ArrowRight') $('next').click();
    if (e.key==='ArrowLeft') $('prev').click();
    if (e.code==='Space' && (presenting || !e.target.matches('button,summary'))) {
      e.preventDefault();
      $('play').click();
    }
  });
  $('btn-jump-watch').onclick=()=>{
    const s=settings();
    $('lv-imp').value=current().imp;
    tools.updateLiveSeverityOptions();
    $('lv-sev').value=String(s.severity);
    $('lv-noise').value=s.noise;
    $('lv-smooth').value=s.smoothing;
    $('lv-design').value=s.design;
    $('lv-dcf').value=dcf();
    tools.switchTab('live',true);
    tools.triggerWatchScan(false);
  };

  function renderAnalysis() {
    const summary = !$('overview').hidden;
    const c=current(),s=settings(),step=summary?state.results.summary:state.results.steps[c.id];
    const rows=(step?.rows||[]).filter(r=>summary || (r.noise===s.noise && r.smoothing===s.smoothing && (!c.key || r[c.key]===s.severity)));
    const missing=!step?.rows?.length;
    $('step-source-tag').textContent=missing?'No results yet':step.source==='outputs'?'Local batch':'Colab';
    $('step-log-view').textContent=(summary?step.markdown:step.log)||'No log captured.';
    $('log-title').textContent=summary?'Summary tables':'Execution log';
    $('data-title').textContent='All measurements ('+rows.length+')';
    $('step-thead').replaceChildren();
    $('step-tbody').replaceChildren();
    const cols=Object.keys(rows[0]||{});
    const header=$('step-thead').insertRow();
    for (const k of cols) {
      const th=document.createElement('th');
      th.textContent=k.replaceAll('_',' ');
      header.append(th);
    }
    for (const r of rows) {
      const tr=$('step-tbody').insertRow();
      for (const k of cols) tr.insertCell().textContent=r[k]??'–';
    }
    show('figures',!!step?.images?.length);
    $('step-figures').replaceChildren();
    for (const fig of step.images||[]) {
      const img=new Image();
      img.className='figure-img';
      img.loading='lazy';
      img.src=fig.url;
      img.alt=fig.name;
      tools.attachZoom(img);
      $('step-figures').append(img);
    }
    show('metric-select',!summary);
    show('bars',!summary);
    $('analysis').querySelector('h2').textContent=summary?'Summary data':'Compare results';
    $('metric-help').textContent=summary?'All conditions in the summary CSV.':
      'Own uses each design’s sampled region. Common uses a square reference for all designs. Arrows indicate the preferred direction.';
    if (summary) return;
    const metric=$('metric-select').value;
    const max=metric.startsWith('ssim')?1:Math.max(...rows.map(r=>r[metric]),0.001);
    $('bars').replaceChildren();
    if (!rows.length) $('bars').textContent=missing?'No batch results yet. Run the Colab notebook and unzip results.zip into results/colab_a100.':
      'No matching batch measurements. The scan above uses the full simulation grid.';
    else for (const d of designs) {
      const block=document.createElement('div');
      block.innerHTML='<strong>'+icon(d)+cap(d)+'</strong>';
      for (const r of rows.filter(r=>r.design===d)) {
        const name=r.dcf||r.state;
        const bar=document.createElement('div');
        bar.className='bar';
        if (s.design===d && name===(index?c.pair[1]:dcf())) bar.classList.add('selected');
        bar.innerHTML='<span></span><i><b></b></i><output></output>';
        bar.firstChild.textContent=labels[name]||name;
        bar.querySelector('b').style.width=Math.max(0,100*r[metric]/max)+'%';
        bar.lastChild.textContent=r[metric]??'–';
        block.append(bar);
      }
      $('bars').append(block);
    }
  }
  $('metric-select').onchange=renderAnalysis;
  $('summary').onclick=()=>{
    pause();
    ++request;
    $('summary').classList.add('active');
    [...$('cases').children].forEach(b=>b.setAttribute('aria-pressed',false));
    show('overview',true);
    show('workspace',false);
    show('btn-rerun-step',false);
    document.querySelector('.settings').hidden=true;
    $('summary-grid').replaceChildren();
    cases.forEach((c,i)=>{
      const rows=state.results.steps[c.id]?.rows||[];
      const btn=document.createElement('button');
      btn.innerHTML='<strong>'+number(i)+' &nbsp; '+c.title+'</strong>';
      btn.onclick=()=>{options[i]=defaults(c);openCase(i);};
      for (const d of designs) {
        const match=rows.filter(r=>r.design===d && r.smoothing==='none' && r.noise==='clean' && (!i || r[c.key]===c.levels[0]));
        const get=key=>match.find(r=>(r.state||r.dcf)===key)?.nrmse_own_pct;
        const result=i ? [get('uncorrected'),get(c.pair[1])] : [get(d==='cartesian'?'fft':'pipe-menon')];
        btn.innerHTML+='<div class="row between">'+cap(d)+'<b>'+result.map(n=>n==null?'–':n+'%').join(' → ')+'</b></div>';
      }
      $('summary-grid').append(btn);
    });
    renderAnalysis();
  };

  $('export').onclick=()=>show('exports',$('exports').hidden);
  document.addEventListener('click',e=>{if(!e.target.closest('.export-wrap')) show('exports',false);});
  for (const type of ['png','video']) $(type).onclick=async()=>{
    pause();
    show('exports',false);
    $('png').disabled=$('video').disabled=true;
    const video=type==='video';
    $('capture-status').textContent=video?'Rendering 8-second demo. Keep this tab visible…':'Rendering slide…';
    try {
      await saveCapture(data,current(),protocol(),labels,video,imageIds.map(id=>$(id).value));
      $('capture-status').textContent='';
    } catch(err) {
      $('capture-status').textContent=err.message;
    } finally {
      $('png').disabled=$('video').disabled=false;
    }
  };
  if (!window.MediaRecorder?.isTypeSupported('video/webm') || !HTMLCanvasElement.prototype.captureStream) {
    show('video',false);
  }
  function resize() {
    if (data && $('overview').hidden && state.activeTab==='steps') draw(frame);
  }
  new ResizeObserver(resize).observe($('path'));
  playerUI(false);
  $('summary').disabled=true;
  return {pause,resize,refresh(){
    $('summary').disabled=false;
    if (!$('overview').hidden) $('summary').click();
    else if (data || request) renderAnalysis();
    else openCase(0);
  }};
}
