/* Parse the server's multipart stream by Content-Length, so JPEG bytes and
 * their metadata are always delivered as one frame even across network chunks. */
(function (root) {
  'use strict';
  class EyeceptFrameParser {
    constructor() { this.buffer = new Uint8Array(0); }
    push(chunk) {
      const data = new Uint8Array(this.buffer.length + chunk.length);
      data.set(this.buffer); data.set(chunk, this.buffer.length);
      this.buffer = data;
      const frames = [];
      for (;;) {
        // Bare CRLFs between parts are the server's keep-alive heartbeat while a camera reconnects.
        let skip = 0;
        while (skip < this.buffer.length && (this.buffer[skip] === 13 || this.buffer[skip] === 10)) skip++;
        if (skip) this.buffer = this.buffer.slice(skip);
        let split = -1;
        for (let i = 0; i + 3 < this.buffer.length; i++) {
          if (this.buffer[i] === 13 && this.buffer[i+1] === 10 &&
              this.buffer[i+2] === 13 && this.buffer[i+3] === 10) { split = i; break; }
        }
        if (split < 0) {
          if (this.buffer.length > 262144) throw new Error('Invalid stream header');
          break;
        }
        const header = new TextDecoder('ascii').decode(this.buffer.slice(0, split));
        const lengthMatch = header.match(/(?:^|\r\n)Content-Length:\s*(\d+)/i);
        const metadataMatch = header.match(/(?:^|\r\n)X-Eyecept-Metadata:\s*([^\r\n]+)/i);
        if (!header.startsWith('--frame\r\n') || !lengthMatch || !metadataMatch) {
          throw new Error('Invalid Eyecept frame header');
        }
        const length = Number(lengthMatch[1]);
        if (!Number.isSafeInteger(length) || length <= 0 || length > 20*1024*1024) {
          throw new Error('Invalid JPEG length');
        }
        const end = split + 4 + length;
        if (this.buffer.length < end + 2) break;
        if (this.buffer[end] !== 13 || this.buffer[end+1] !== 10) throw new Error('Invalid frame boundary');
        const metadata = JSON.parse(atob(metadataMatch[1].trim()));
        frames.push({jpeg: this.buffer.slice(split + 4, end), metadata});
        this.buffer = this.buffer.slice(end + 2);
      }
      return frames;
    }
  }
  root.EyeceptFrameParser = EyeceptFrameParser;
})(globalThis);

// Fetch recordings on demand so the download list adds no traffic while monitoring.
if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    for (const panel of document.querySelectorAll('.camera-panel[data-camera-id]')) {
      const details = document.createElement('details');
      details.className = 'saved-recordings mt-2 small';
      const summary = document.createElement('summary');
      summary.textContent = 'Saved recordings';
      const list = document.createElement('ul');
      list.className = 'mt-2';
      details.append(summary, list);
      panel.append(details);

      details.addEventListener('toggle', async () => {
        if (!details.open) return;
        list.textContent = 'Loading recordings…';
        try {
          const response = await fetch('/hand_debug_results/' + encodeURIComponent(panel.dataset.cameraId), {cache: 'no-store'});
          if (!response.ok) throw new Error('Recordings unavailable');
          const {videos} = await response.json();
          const items = [];
          for (const video of videos) {
            if (!video.bytes || !video.url) continue;
            const item = document.createElement('li');
            const name = document.createElement('span');
            name.style.overflowWrap = 'anywhere';
            name.textContent = video.filename;
            item.append(name, document.createElement('br'));
            for (const [label, url] of [['Download MP4', video.url], ['Download measurements (.jsonl)', video.metadata_url]]) {
              if (!url) continue;
              const link = document.createElement('a');
              link.textContent = label;
              link.href = url;
              link.download = '';
              item.append(link, document.createTextNode('  '));
            }
            items.push(item);
          }
          list.replaceChildren(...items);
          if (!items.length) list.textContent = 'No saved recordings for this camera yet.';
        } catch {
          list.textContent = 'Could not load recordings. Close and reopen to retry.';
        }
      });
    }
  }, {once: true});
}

if (typeof document !== 'undefined') document.addEventListener('DOMContentLoaded', () => {
  const notice = document.querySelector('#alertModal.monitor-notice');
  const feed = document.querySelector('.camera-panel canvas');
  if (!notice || !feed) return;
  const style = document.createElement('style');
  style.textContent = String.raw`
#alertModal.monitor-notice {position:absolute; margin:0; padding:0; border:0; background:transparent; z-index:1050; width:max-content; display:none; overflow:auto; border-radius:18px; box-shadow:0 4px 20px #20334b26;}
#alertModal .notice-body {width:420px; background:#fff; border-radius:18px; padding:25px; text-align:center; box-sizing:border-box; max-width:100%; color:#243448;}
#alertModal .notice-body::before {width:90px; height:90px; background:#ffefef; color:#ff3b30; border-radius:50%; margin:auto; display:flex; align-items:center; justify-content:center; font-size:40px; content:"\f071";font-family:"Font Awesome 5 Free",FontAwesome;font-weight:900;}
#alertModal[data-level="2"] .notice-body::before {background:#fff6df;color:#ac8033;}
#alertModal #alertTitle {margin-top:20px; font-size:1.5rem;}
#alertModal #alertText {color:#666; margin-top:10px;}
#alertModal #alertSms { color:#888; font-size:13px; margin-top:6px;}
#alertModal .notice-dismiss {margin-top:20px; width:100%; border:none; background:#35507a; color:#fff; height:50px; border-radius:12px; font-size:16px;}
`;
  document.head.append(style);
  document.body.append(notice);
  function place() {
    const rect = feed.getBoundingClientRect();
    const side = rect.left >= 245;
    const width = Math.min(420, side ? rect.left - 20 : document.documentElement.clientWidth - 16);
    notice.style.maxWidth = width + 'px';
    notice.style.left = (side ? 8 : (document.documentElement.clientWidth - width) / 2) + 'px';
    notice.style.top = '8px';
    notice.style.maxHeight = (side ? innerHeight - 16 : Math.max(1, rect.top + scrollY - 16)) + 'px';
  }
  place();
  new ResizeObserver(place).observe(document.body);
  window.addEventListener('resize', place);
  new MutationObserver(place).observe(notice, {attributes:true, attributeFilter:['data-event-id']});
});

if (typeof document !== 'undefined') document.addEventListener('DOMContentLoaded', () => {
  if (!document.querySelector('#alertModal')) return;
  const watching = new Set();
  const container = document.createElement('div');
  container.style.cssText = 'position:absolute;left:50%;transform:translateX(-50%);width:max-content;top:4px;z-index:100000;max-width:min(360px,90vw);pointer-events:none';
  container.setAttribute('role', 'status');
  document.body.append(container);
  const pending = [];
  function display() {
    if (!pending.length) return;
    const {message, warning} = pending.shift();
    container.textContent = warning ? message : '\u2713 ' + message;
    container.style.cssText += ';padding:7px 12px;border-radius:8px;font-size:14px;line-height:18px;overflow-wrap:anywhere;background:' +
      (warning ? '#fff2da;color:#704b14' : '#eaf5ee;color:#27503a');
    const feeds = [...document.querySelectorAll('.camera-panel canvas')];
    const top = scrollY + 4;
    container.style.top = top + 'px';
    const box = container.getBoundingClientRect();
    if (feeds.some(feed => {
      const r = feed.getBoundingClientRect();
      return box.right > r.left && box.left < r.right && box.bottom > r.top && box.top < r.bottom;
    })) container.style.top = '4px';
    setTimeout(() => {container.textContent = ''; container.style.padding = '0'; display();}, 5000);
  }
  async function notify(id, status, warning) {
    const key = 'eyecept-sms-toast-' + id + '-' + status;
    if (localStorage.getItem(key)) return;
    let name = 'Camera unavailable';
    try {
      const response = await fetch('/operator_alerts', {cache:'no-store'});
      if (response.ok) {
        const template = document.createElement('template');
        template.innerHTML = await response.text();
        const time = template.content.querySelector('[data-alert-id="' + id + '"] .alert-time');
        name = time?.firstChild?.textContent.trim() || name;
      }
    } catch { /* The SMS result is still available. */ }
    if (document.hidden) {
      await new Promise(resolve => {
        function visible() {
          if (document.hidden) return;
          document.removeEventListener('visibilitychange', visible);
          resolve();
        }
        document.addEventListener('visibilitychange', visible);
      });
    }
    function enqueue() {
      if (localStorage.getItem(key)) return;
      localStorage.setItem(key, '1');
      pending.push({message:name + ' · ' + status, warning});
      if (!container.textContent) display();
    }
    if (navigator.locks) await navigator.locks.request(key, enqueue);
    else enqueue();
  }
  window.watchSms = async function (id, simulated = false) {
    if (simulated === true && Number.isSafeInteger(id)) {
      await notify(id, 'SMS sent successfully', false);
      return;
    }
    if (!Number.isSafeInteger(id) || watching.has(id)) return;
    watching.add(id);
    try {
      const deadline = Date.now() + 180000;
      let accepted = false;
      while (Date.now() < deadline) {
        try {
          const response = await fetch('/sms_status/' + id, {cache:'no-store'});
          if (response.ok) {
            const s = await response.json(), c = s.counts || {};
            if (!s.enabled) return;
            if (c.failed) {await notify(id, 'SMS warning: ' + (s.failure || 'sending failed'), true); return;}
            if (s.recipients && c.processed && (c.processed || 0) + (c.sent || 0) + (c.delivered || 0) === s.recipients) {
              await notify(id, 'SMS sent successfully', false); accepted = true;
            } else if (s.recipients && (c.sent || 0) + (c.delivered || 0) === s.recipients) {
              if (c.delivered === s.recipients) {await notify(id, 'SMS delivered', false); return;}
              await notify(id, 'SMS sent', false);
              accepted = true;
            } else if (s.recipients && (c.accepted || 0) + (c.sent || 0) + (c.delivered || 0) === s.recipients) {
              await notify(id, 'SMS accepted by gateway', false);
              accepted = true;
            }
          }
        } catch { /* Retry status reads without sending another SMS. */ }
        await new Promise(resolve => setTimeout(resolve, 2500));
      }
      if (!accepted) await notify(id, 'SMS sending could not be confirmed', true);
    } finally {watching.delete(id);}
  };
});
