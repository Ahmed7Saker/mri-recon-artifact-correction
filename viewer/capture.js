'use strict';

// The viewer and exported slides use the same downsampled scanner paths, in units of Δk.
function drawTrajectory(ctx,w,h,scan,done) {
  ctx.clearRect(0,0,w,h);
  ctx.save();
  const side=Math.min(w,h), scale=side/148;
  ctx.translate(w/2,h/2);
  ctx.scale(scale,-scale);
  ctx.lineWidth=.65/scale;
  ctx.strokeStyle='#19262d';
  ctx.beginPath();
  for(let i=-64;i<=64;i+=16){
    ctx.moveTo(-64,i); ctx.lineTo(64,i);
    ctx.moveTo(i,-64); ctx.lineTo(i,64);
  }
  ctx.stroke();
  ctx.strokeStyle='#425361';
  ctx.beginPath();
  ctx.moveTo(-70,0); ctx.lineTo(70,0);
  ctx.moveTo(0,-70); ctx.lineTo(0,70);
  ctx.stroke();

  const shifted=['gradients','motion'].includes(scan.imperfection);
  function trace(points,color,width) {
    ctx.lineWidth=width;
    ctx.strokeStyle=color;
    ctx.beginPath();
    for (const [x,y] of points) ctx.lineTo(x,y);
    ctx.stroke();
  }
  scan.planned_shots.forEach((points,i)=>{
    if (i>=done) trace(points,'#263742',.35);
    else if (shifted) trace(points,'#9c8bea99',.36);
  });
  const dense=scan.design!=='spiral';
  for (let i=0;i<done-1;i++) trace(scan.actual_shots[i],dense?'#42dccd99':'#42e4d4',dense ? .26 : .4);
  const last=scan.actual_shots[done-1];
  trace(last,'#ffbd67',.86);
  ctx.fillStyle='#ffd484';
  ctx.beginPath();
  ctx.arc(...last.at(-1),1.3,0,2*Math.PI);
  ctx.fill();
  ctx.restore();
  ctx.fillStyle='#9badbc';
  ctx.font=Math.max(11,side*.041)+'px Segoe UI, sans-serif';
  ctx.fillText('kᵧ',w/2+6,h/2-.42*side);
  ctx.fillText('kₓ',w/2+.425*side,h/2+14);
}

// Render a clean 16:9 slide or silent scan movie without capturing the desktop.
async function saveCapture(scan,study,protocol,labels,video,selection) {
  const canvas=document.createElement('canvas');
  canvas.width=1920;
  canvas.height=1080;
  const ctx=canvas.getContext('2d');
  const get=id=>scan.comparisons.find(x=>x.id===id);
  const pair=(video?study.pair:selection).map(get);
  const final=get(study.moving);
  const scored=get(study.imp==='none'?'recon':study.pair[1]);
  const images=new Map();
  await Promise.all([...pair,...(video?scan.frames:[])].map(async item=>{
    const img=new Image();
    img.src=item.img;
    await img.decode();
    images.set(item,img);
  }));
  const mint='#56e0cd', white='#f3f7fc', muted='#a1b1c3';
  function text(value,x,y,size,color=white,weight=500) {
    ctx.fillStyle=color;
    ctx.font=weight+' '+size+'px "Segoe UI", sans-serif';
    ctx.fillText(value,x,y);
  }
  function rect(x,y,w,h,color) {
    ctx.fillStyle=color;
    ctx.fillRect(x,y,w,h);
  }
  function paint(i) {
    const f=scan.frames[i], complete=i===scan.frames.length-1;
    rect(0,0,1920,1080,'#0b1017');
    text('MRI STUDIO     /     CASE 0'+study.id[4],76,70,25,mint,600);
    text(study.title,72,148,60,white,600);
    text(protocol,76,205,29,muted);
    for (let j=0;j<3;j++) {
      const x=72+j*600;
      rect(x,250,576,610,'#020509');
      const item=pair[j-1];
      text(j?labels[item.id]:'k-space trajectory',x+24,302,31,white,600);
      ctx.save();
      ctx.translate(x+50,320);
      if (!j) drawTrajectory(ctx,476,476,scan,f.shots_done);
      else {
        const moving=!complete && item===final;
        ctx.drawImage(images.get(moving?f:item),0,0,476,476);
      }
      ctx.restore();
      const caption=!j?'TR '+f.shots_done+' / '+scan.n_shots :
        item.id==='truth'?'Reference at TE '+scan.TE_ms+' ms':
        item.id==='b0_map'?'Field RMS error '+scan.extra_info.field_map_rms_hz+' Hz':
        !item.metrics?(study.imp==='b0'?'Corrected':'Image')+' − truth · ±'+(study.imp==='none'?10:20)+'%':
        !complete && item===final?'NRMSE  '+f.nrmse_own_pct+'%':'Final NRMSE  '+item.metrics.nrmse_own_pct+'%';
      text(caption,x+24,837,26,j===1?mint:muted);
    }
    rect(72,891,1776,6,'#24313e');
    rect(72,891,1776*f.shots_done/scan.n_shots,6,mint);
    const result=scored.metrics;
    const details=complete
      ? labels[scored.id]+'     /     NRMSE  '+result.nrmse_own_pct+'%      ·      SSIM  '+result.ssim_own+'      ·      PSNR  '+result.psnr_own_db+' dB'
      : labels[final.id]+' in progress     /     '+f.shots_done+' of '+scan.n_shots+' imaging shots';
    text(details,74,990,33,white,600);
    text(scan.scan_s.toFixed(2)+' s scan',1590,990,32,mint);
  }
  let blob;
  if (!video) {
    paint(scan.frames.length-1);
    blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
  } else {
    const stream=canvas.captureStream(24);
    try {
      const recorder=new MediaRecorder(stream,{mimeType:'video/webm',videoBitsPerSecond:8000000});
      const chunks=[];
      const finished=new Promise((resolve,reject)=>{
        recorder.ondataavailable=e=>chunks.push(e.data);
        recorder.onstop=()=>resolve(new Blob(chunks,{type:'video/webm'}));
        recorder.onerror=()=>reject(new Error('Video recording failed in this browser.'));
      });
      recorder.start();
      // Start at the first paint. An animation callback can be timestamped
      // slightly earlier than performance.now() in the calling task.
      const start=await new Promise(requestAnimationFrame);
      let elapsed=0;
      while (elapsed<8000 && recorder.state==='recording') {
        paint(Math.min(scan.frames.length-1,Math.floor(elapsed*scan.frames.length/5500)));
        elapsed=Math.max(0,(await new Promise(requestAnimationFrame))-start);
      }
      if (recorder.state!=='inactive') recorder.stop();
      blob=await finished;
    } finally {
      stream.getTracks().forEach(t=>t.stop());
    }
  }
  if (!blob?.size) throw new Error('The browser returned an empty capture.');
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);
  link.download='MRI-'+study.id+'-'+scan.design+(video?'.webm':'.png');
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),60000);
}
