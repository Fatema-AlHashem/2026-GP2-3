(() => {
  const el = name => document.getElementById('pair-' + name);
  const form = el('form'), status = el('status'), player = el('player');
  bindDepartureControls('pair');
  // job: the server replay this page follows; upload: the upload in progress ({promise, abort}) or null.
  let job = null, timer = null, generation = 0, upload = null, lastStatus = null;
  const RUNNING = ['sending', 'uploading', 'initializing', 'processing', 'paused'];
  const mb = n => (n / 1048576).toFixed(1);
  const clock = s => !Number.isFinite(s) || s < 0 ? '…' : s < 90 ? Math.ceil(s) + ' s' : Math.round(s / 60) + ' min';
  // ROIs and files can change whenever no upload or replay is running (also after a replay finished).
  const locked = () => !!upload || el('start').disabled;
  function say(text, failed) { status.textContent = text; status.classList.toggle('text-danger', !!failed); }
  el('enable').addEventListener('change', async () => {
    el('panel').hidden = !el('enable').checked;
    if (el('enable').checked && !job && !upload) {
      try {
        // Re-attach to this session's replay after a page reload, so it can always be followed or reset.
        const current = await api('/paired_replay/current');
        if (current.id && !job) { job=current.id; poll(++generation); }
      } catch(e) { say(e.message, true); }
    }
  });
  for (const key of ['a','b']) {
    const input = el(key), video = el(key+'-source'), canvas = el(key+'-roi');
    const ctx = canvas.getContext('2d'), value = form.elements[key+'_roi'];
    const label = key === 'a' ? 'Camera A' : 'Camera B';
    // The first frame is captured once into `still`; every redraw clears the canvas and paints `still`, so ROI
    // rectangles never accumulate. (Chrome reports a hidden, paused <video> as loaded before it has decoded a
    // displayable frame: drawing it then paints nothing. A seek forces a decoded frame.)
    const still = document.createElement('canvas'), stillCtx = still.getContext('2d');
    let blob = null, origin = null, ready = false, loading = 0;
    function current() { try { return JSON.parse(value.value); } catch (e) { return null; } }
    function draw(rect) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (ready) ctx.drawImage(still, 0, 0, canvas.width, canvas.height);
      if (rect) {
        ctx.lineWidth = 3; ctx.strokeStyle = '#00e694';
        const sx=canvas.width/480, sy=canvas.height/270;
        ctx.strokeRect(rect[0]*sx,rect[1]*sy,(rect[2]-rect[0])*sx,(rect[3]-rect[1])*sy);
      }
    }
    function point(e) {
      const b = canvas.getBoundingClientRect();
      return [Math.round(Math.max(0,Math.min(1,(e.clientX-b.left)/b.width))*480),
              Math.round(Math.max(0,Math.min(1,(e.clientY-b.top)/b.height))*270)];
    }
    function rectangle(p) { return [Math.min(origin[0],p[0]),Math.min(origin[1],p[1]),Math.max(origin[0],p[0]),Math.max(origin[1],p[1])]; }
    function painted() {
      const d = stillCtx.getImageData(0, 0, still.width, still.height).data;
      for (let i = 3; i < d.length; i += 16) if (d[i] > 0) return true;
      return false;
    }
    function capture(token) {
      if (token !== loading) return;
      stillCtx.clearRect(0, 0, still.width, still.height);
      stillCtx.drawImage(video, 0, 0, still.width, still.height);
      if (!painted()) { status.textContent = label + ': this browser could not decode the video frames of this MP4. Use an H.264 MP4.'; return; }
      ready = true; canvas.hidden = false; draw(current());
      if (status.textContent.startsWith('Loading')) status.textContent = '';
    }
    input.onchange = () => {
      const token = ++loading;
      if (blob) URL.revokeObjectURL(blob);
      blob = null; ready = false; origin = null; value.value = 'null'; canvas.hidden = true;
      if (!input.files[0]) { video.removeAttribute('src'); video.load(); return; }
      status.textContent = 'Loading ' + label + ' preview…';
      blob = URL.createObjectURL(input.files[0]);
      video.addEventListener('loadeddata', () => {
        if (token !== loading) return;
        const scale = Math.min(480/video.videoWidth, 270/video.videoHeight);
        if (!Number.isFinite(scale)) { status.textContent = label + ': this MP4 has no video track the browser can show.'; return; }
        canvas.width = still.width = Math.max(1,Math.round(video.videoWidth*scale));
        canvas.height = still.height = Math.max(1,Math.round(video.videoHeight*scale));
        let done = false;
        const finish = () => { if (!done) { done = true; capture(token); } };
        video.addEventListener('seeked', finish, {once: true});
        setTimeout(finish, 3000);
        video.currentTime = Math.min(0.04, (video.duration || 0.08) / 2);
      }, {once: true});
      video.preload = 'auto'; video.src = blob; video.load();
    };
    video.onerror = () => { if (input.files[0]) status.textContent = label + ': this browser could not preview the selected MP4.'; };
    canvas.onpointerdown = e => { if (locked() || !ready) return; origin=point(e); canvas.setPointerCapture(e.pointerId); };
    canvas.onpointermove = e => { if(origin) draw(rectangle(point(e))); };
    canvas.onpointerup = e => {
      if(!origin) return;
      const r = rectangle(point(e)); origin=null;
      value.value = JSON.stringify(r[2]>r[0] && r[3]>r[1] ? r : null); draw(current());
    };
    canvas.onpointercancel = () => { origin=null; draw(current()); };
    form.querySelector('[data-clear="'+key+'"]').onclick = () => { if (!locked()) { value.value='null'; draw(null); } };
  }
  async function api(url, options) {
    const r=await fetch(url,options);
    if (!r.ok) {
      const data=await r.json().catch(()=>({}));
      const err=new Error(data.error || 'Replay request failed (HTTP '+r.status+')'); err.status=r.status; err.data=data; throw err;
    }
    return r.json();
  }
  function buttons(state) {
    const running = RUNNING.includes(state);
    el('start').disabled = running;
    el('pause').disabled = !['processing','playing'].includes(state);
    el('resume').disabled = !['paused','completed'].includes(state);
    // Reset (or Cancel while uploading) is available whenever there is something to stop.
    el('reset').disabled = !job && !upload;
    el('reset').textContent = upload ? 'Cancel upload' : 'Reset';
    for(const field of form.querySelectorAll('fieldset')) field.disabled=running;
  }
  function describe(data) {
    const pct = data.duration > 0 ? ' (' + Math.min(100, Math.floor(100*data.timestamp/data.duration)) + '%)' : '';
    const of = data.duration > 0 ? ' of ' + data.duration.toFixed(1) + ' s' : '';
    switch (data.status) {
      case 'uploading': return 'The server is receiving the videos…';
      case 'initializing': return 'Upload complete. Starting the GPU models and opening both videos…';
      case 'processing': return 'Processing on the server · ' + data.timestamp.toFixed(1) + ' s' + of + pct + ' · ' + departureLabel(data)
        + (data.seconds_since_progress > 60 ? ' · no new frame for ' + clock(data.seconds_since_progress) + ' (Reset if it stays like this)' : '');
      case 'paused': return 'Paused at ' + data.timestamp.toFixed(1) + ' s' + of + ' · ' + departureLabel(data);
      case 'completed': return 'Completed · the combined video is ready below. Start runs a new experiment.';
      case 'failed': return 'Failed: ' + (data.error || 'Replay processing failed') + ' Choose Start to try again.';
      default: return data.status;
    }
  }
  function forget(message, failed) {
    ++generation; clearTimeout(timer); job=null; player.pause(); player.removeAttribute('src'); player.load();
    player.hidden=el('save').hidden=el('preview').hidden=true; say(message || '', failed); buttons(null);
  }
  async function poll(version) {
    if (!job || version!==generation) return;
    try {
      const base='/paired_replay/'+job, data=await api(base);
      if(version!==generation) return;
      lastStatus = data.status;
      // A replay this page did not upload (e.g. after a reload) that is still receiving videos cannot finish:
      // its upload belonged to the previous page. Show it as such; the server removes it within seconds.
      say(data.status==='uploading' && !upload ? 'A previous upload from this browser is being discarded…' : describe(data), data.status==='failed');
      buttons(data.status);
      if(data.status==='completed') {
        clearTimeout(timer); el('preview').hidden=true; player.hidden=false;
        if (player.getAttribute('src') !== base+'/combined.mp4') player.src=base+'/combined.mp4';
        el('save').href=base+'/combined.mp4?save=1'; el('save').hidden=false;
        return;
      }
      if(data.status==='failed' || data.status==='reset') return;
      if(data.preview && data.status!=='paused') {el('preview').src=base+'/preview?t='+data.timestamp; el('preview').hidden=false;}
    } catch(e) {
      if(version!==generation) return;
      if (e.status===404) {
        forget(lastStatus === 'uploading'
          ? 'The previous upload did not finish (the page was reloaded or the connection dropped). Choose Start to upload again.'
          : 'This replay is no longer on the server (it was reset or expired). Choose Start for a new one.');
        return;
      }
      say(e.message + ' · retrying…', true);
    }
    timer=setTimeout(()=>poll(version),800);
  }
  form.onsubmit=async e=>{
    e.preventDefault();
    if (upload || el('start').disabled) return;
    if (job) forget('');   // a finished replay is replaced by the new one (the server removes it)
    const body=new FormData(form);
    for (const [key, value] of Object.entries(readDepartureSettings('pair'))) body.set(key, value);
    const total=[el('a').files[0], el('b').files[0]].reduce((s, f) => s + (f ? f.size : 0), 0), began=performance.now();
    upload=eyeceptUpload('/paired_replay', body, (sent, size, done) => {
      size = size || total;
      if (done) { say('Upload complete (' + mb(size) + ' MB). The server is checking both videos…'); return; }
      const rate = sent / Math.max(.5, (performance.now() - began) / 1000);
      say('Uploading videos: ' + mb(sent) + ' of ' + mb(size) + ' MB (' + Math.floor(100*sent/Math.max(1, size)) + '%) · '
          + (rate*8/1e6).toFixed(1) + ' Mbit/s · about ' + clock((size - sent) / rate) + ' left');
    });
    buttons('sending'); say('Uploading videos: 0 of ' + mb(total) + ' MB…');
    try {
      const res=await upload.promise; upload=null;
      if (res.ok) { job=res.data.id; say(describe(res.data)); buttons(res.data.status); poll(++generation); return; }
      if (res.status===409 && res.data.id) { job=res.data.id; say(res.data.error, true); poll(++generation); return; }
      throw new Error(res.data.error || ('The server rejected the replay (HTTP ' + res.status + ').'));
    } catch(err) { upload=null; say(err.message, !err.cancelled); buttons(null); }
  };
  for(const action of ['pause','resume','reset']) el(action).onclick=async()=>{
    if (action==='reset' && upload) { upload.abort(); return; }
    if(!job) return;
    try {
      if(action!=='reset' && !player.hidden) {if(action==='pause') player.pause(); else await player.play(); return;}
      await api('/paired_replay/'+job+'/'+action,{method:'POST'});
      if(action==='reset') forget('Replay reset. Choose Start for a new one.');
    } catch(e) {
      if (action==='reset' && e.status===404) { forget('Replay reset. Choose Start for a new one.'); return; }
      say(e.message, true);
    }
  };
  player.onplay=()=>buttons('playing'); player.onpause=player.onended=()=>{if(job&&!player.hidden)buttons('completed');};
  buttons(null);
})();
