// Browser cameras (hosted server). A webcam registered from this computer is streamed to Eyecept by any open Eyecept
// page here, only while an operator monitors it: the server asks for frames, the page opens the webcam, and closes it
// again as soon as the server stops asking. No page shows a preview. One tab streams; the others wait.
(() => {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;

    const WIDTHS = [640, 960, 1280];
    const MAX_FPS = 10;   // about what the server analyses per camera; more frames would only cost upload bandwidth
    const IN_FLIGHT = 3;
    // A camera that could not be opened (e.g. unplugged) is tried again after 2 s, or at once when the system reports
    // a camera change (plugged back in).
    const RETRY_AFTER_FAILURE_MS = 2000;

    const videoInputs = async () =>
        (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput' && d.deviceId);

    async function cameraPermission() {
        try {
            return (await navigator.permissions.query({name: 'camera'})).state;
        } catch (e) {
            return 'prompt';
        }
    }

    // Add/Update Camera: fill the Source list with this computer's cameras by name. Camera permission is asked once;
    // the camera is closed again at once.
    window.eyeceptListCameras = async (select, labelInput) => {
        // With a one-time permission, browsers reveal camera names only while a camera is open: list, then close.
        const probe = (await cameraPermission()) === 'granted' ? null
            : await navigator.mediaDevices.getUserMedia({video: true});
        let devices;
        try {
            devices = await videoInputs();
        } finally {
            if (probe) probe.getTracks().forEach(track => track.stop());
        }
        const keep = select.querySelector('option[value="current"]');
        const chosen = select.value;
        select.replaceChildren(...(keep ? [keep] : []));
        devices.forEach((device, index) => {
            const label = (device.label || `Camera ${index + 1}`).trim();
            if (!keep || keep.textContent.trim() !== label) select.append(new Option(label, device.deviceId));
        });
        if ([...select.options].some(option => option.value === chosen)) select.value = chosen;
        const sync = () => { labelInput.value = (select.selectedOptions[0]?.textContent || '').trim(); };
        select.addEventListener('change', sync);
        sync();
        return devices.length;
    };

    const streamers = new Map();
    const failedAt = new Map();

    class Streamer {
        constructor(camera) {
            this.camera = camera;
            this.stopped = false;
            this.inFlight = 0;
            this.width = 1;
            this.sent = 0;
            this.nextSend = 0;
            this.windowStart = 0;     // set by the first upload, so the webcam's opening time is not counted as slowness
            this.run();
        }

        async open() {
            const ideal = {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 15}};
            try {
                return await navigator.mediaDevices.getUserMedia({video: {...ideal, deviceId: {exact: this.camera.device}}});
            } catch (error) {
                if (!['OverconstrainedError', 'NotFoundError'].includes(error.name)) throw error;
                // The browser renewed the camera's id: find it by name.
                const match = (await videoInputs()).find(d => d.label.trim() === this.camera.label);
                if (!match) throw error;
                return navigator.mediaDevices.getUserMedia({video: {...ideal, deviceId: {exact: match.deviceId}}});
            }
        }

        async run() {
            try {
                this.stream = await this.open();
                if (this.stopped) return;
                const track = this.stream.getVideoTracks()[0];
                // 'ended' = the camera was unplugged or taken away by the system (never fired by our own stop()).
                track.addEventListener('ended', () => { this.reportStopped(); this.stop(); });
                if (window.MediaStreamTrackProcessor) await this.pumpFrames(track);
                else await this.pumpVideo();
            } catch (error) {
                failedAt.set(this.camera.link, Date.now());
                console.warn('Eyecept camera could not be opened:', error.name || error);
                this.reportStopped();
            } finally {
                this.stop();
            }
        }

        // Tell the server at once that this camera stopped, so Monitoring shows it Offline within seconds (PBI-15)
        // instead of waiting for frames to time out. Frames captured after this report clear it; a frame captured
        // earlier but still uploading does not (same clock as X-Frame-Time on frames).
        reportStopped() {
            fetch(`/browser_camera/${this.camera.link}/frame`, {
                method: 'POST', cache: 'no-store', credentials: 'same-origin',
                headers: {'X-Eyecept-Camera': '1', 'X-Eyecept-Camera-State': 'stopped', 'X-Frame-Time': String(Date.now())},
            }).catch(() => {});
        }

        // Chrome and Edge: frames arrive as the camera delivers them, also while this tab is in the background.
        async pumpFrames(track) {
            const reader = new MediaStreamTrackProcessor({track}).readable.getReader();
            this.cancel = () => reader.cancel().catch(() => {});
            while (!this.stopped) {
                const {value: frame, done} = await reader.read();
                if (done) break;
                try {
                    if (this.ready()) await this.send(frame, frame.displayWidth, frame.displayHeight);
                } finally {
                    frame.close();
                }
            }
        }

        // Other browsers: keep this tab visible while the camera is monitored.
        async pumpVideo() {
            const video = document.createElement('video');
            video.muted = true;
            video.playsInline = true;
            video.srcObject = this.stream;
            await video.play();
            this.cancel = () => { video.srcObject = null; };
            while (!this.stopped) {
                if (this.ready() && video.readyState >= 2) await this.send(video, video.videoWidth, video.videoHeight);
                await new Promise(resolve => setTimeout(resolve, 15));
            }
        }

        ready() {
            // Paced to an AVERAGE of MAX_FPS. The former fixed minimum gap (83 ms for 12 fps) sent only every second
            // frame of a 15 fps webcam (7.5 fps); this schedule sends 10 of every 15.
            const now = performance.now();
            if (this.inFlight >= IN_FLIGHT || now < this.nextSend) return false;
            this.nextSend = Math.max(this.nextSend + 1000 / MAX_FPS, now - 1000 / MAX_FPS);
            return true;
        }

        adapt() {
            // Fit the upload speed: smaller frames when fewer than 6 per second get through, larger above 10.
            if (!this.windowStart) {
                this.windowStart = performance.now();
                return;
            }
            const elapsed = performance.now() - this.windowStart;
            if (elapsed < 3000) return;
            const fps = this.sent * 1000 / elapsed;
            if (fps < 6 && this.width > 0) this.width -= 1;
            else if (fps > 10 && this.width < WIDTHS.length - 1) this.width += 1;
            this.sent = 0;
            this.windowStart = performance.now();
        }

        async send(source, sourceWidth, sourceHeight) {
            if (!sourceWidth || !sourceHeight) return;
            this.adapt();
            const width = Math.min(WIDTHS[this.width], sourceWidth);
            const height = Math.round(sourceHeight * width / sourceWidth);
            if (!this.canvas || this.canvas.width !== width || this.canvas.height !== height) {
                this.canvas = window.OffscreenCanvas ? new OffscreenCanvas(width, height) : document.createElement('canvas');
                this.canvas.width = width;
                this.canvas.height = height;
                this.context = this.canvas.getContext('2d');
            }
            this.context.drawImage(source, 0, 0, width, height);
            const blob = this.canvas.convertToBlob
                ? await this.canvas.convertToBlob({type: 'image/jpeg', quality: 0.7})
                : await new Promise(resolve => this.canvas.toBlob(resolve, 'image/jpeg', 0.7));
            if (blob && !this.stopped) this.upload(blob);
        }

        upload(blob) {
            this.inFlight += 1;
            // A frame that has not arrived within 8 s is abandoned, so a stalled connection cannot hold every upload
            // slot and silently stop the stream.
            const signal = window.AbortSignal && AbortSignal.timeout ? AbortSignal.timeout(8000) : undefined;
            fetch(`/browser_camera/${this.camera.link}/frame`, {
                method: 'POST', body: blob, cache: 'no-store', credentials: 'same-origin', signal,
                headers: {'Content-Type': 'image/jpeg', 'X-Eyecept-Camera': '1', 'X-Frame-Time': String(Date.now())},
            })
                .then(response => {
                    // Only the server's answer ends streaming: "not wanted", or this browser is not (or no longer)
                    // linked to the camera. A gateway error or a busy server is temporary: keep sending.
                    if (response.ok) return response.json();
                    return {want: ![401, 403, 404, 409].includes(response.status)};
                })
                .then(reply => {
                    if (reply.want) this.sent += 1;
                    else this.stop();
                })
                .catch(() => {})  // a dropped or timed-out connection: the next frame tries again
                .finally(() => { this.inFlight -= 1; });
        }

        stop() {
            if (this.stopped) return;
            this.stopped = true;
            if (this.cancel) this.cancel();
            if (this.stream) this.stream.getTracks().forEach(track => track.stop());
            if (streamers.get(this.camera.link) === this) streamers.delete(this.camera.link);
        }
    }

    async function check() {
        let reply;
        try {
            const response = await fetch('/browser_camera/assignments', {cache: 'no-store', credentials: 'same-origin'});
            if (!response.ok) return true;
            reply = await response.json();
        } catch (e) {
            return true;  // offline for a moment: keep checking
        }
        const wanted = new Set();
        for (const camera of reply.cameras || []) {
            if (!camera.want) continue;
            wanted.add(camera.link);
            const recentFailure = Date.now() - (failedAt.get(camera.link) || 0) < RETRY_AFTER_FAILURE_MS;
            if (!streamers.has(camera.link) && !recentFailure) streamers.set(camera.link, new Streamer(camera));
        }
        for (const [link, streamer] of streamers) if (!wanted.has(link)) streamer.stop();
        return Boolean(reply.linked);
    }

    async function serve() {
        if (!(await check())) return;  // no camera is registered from this browser
        // A worker's timer keeps its pace in a background tab (page timers are slowed there).
        let ticker = null;
        try {
            ticker = new Worker('/assets/js/browser_camera_tick.js');
        } catch (e) {
            ticker = null;
        }
        // The worker ticks every second; a camera being plugged in wakes the loop at once.
        let wake = null;
        navigator.mediaDevices.addEventListener?.('devicechange', () => {
            failedAt.clear();
            if (wake) wake();
        });
        const tick = () => new Promise(resolve => {
            wake = resolve;
            if (ticker) ticker.addEventListener('message', resolve, {once: true});
            else setTimeout(resolve, 1000);
        });
        while (true) {
            await tick();
            if (!(await check())) break;
        }
        for (const streamer of streamers.values()) streamer.stop();
        if (ticker) ticker.terminate();
    }

    if (navigator.locks) navigator.locks.request('eyecept-browser-camera', serve);
    else serve();
})();
