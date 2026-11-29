// Paces browser_camera.js: a dedicated worker's timer is not slowed down when the page is in a background tab.
setInterval(() => postMessage(0), 1000);   // was 3 s: a camera starts and recovers within about 1 s
