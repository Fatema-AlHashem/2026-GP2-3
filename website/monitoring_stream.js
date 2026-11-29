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
        list.textContent = 'Loading recordingsâ€¦';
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
