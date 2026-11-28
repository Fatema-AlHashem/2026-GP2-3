(() => {
    const token = document.querySelector('meta[name="csrf-token"]').content;
    const originalFetch = window.fetch.bind(window);
    window.fetch = (input, options = {}) => {
        const req = input instanceof Request ? input : null;
        const url = new URL(req ? req.url : input, document.baseURI);
        const method = (options.method || req?.method || 'GET').toUpperCase();
        if (url.origin === location.origin && !['GET', 'HEAD', 'OPTIONS'].includes(method)) {
            const headers = new Headers(options.headers || req?.headers);
            headers.set('X-CSRF-Token', token);
            options = {...options, headers};
        }
        return originalFetch(input, options);
    };

    // Uploads with byte progress and cancellation (fetch cannot report upload progress).
    // onProgress(loaded, total, done): done is true once every byte has reached the server.
    // Returns {promise, abort}; the promise resolves to {ok, status, data} and rejects with
    // error.cancelled = true after abort(), or with a connection error.
    window.eyeceptUpload = (url, body, onProgress = () => {}) => {
        const xhr = new XMLHttpRequest();
        const promise = new Promise((resolve, reject) => {
            xhr.open('POST', url);
            xhr.setRequestHeader('X-CSRF-Token', token);
            xhr.upload.onprogress = e => onProgress(e.loaded, e.lengthComputable ? e.total : 0, false);
            xhr.upload.onload = e => onProgress(e.loaded, e.lengthComputable ? e.total : 0, true);
            xhr.onload = () => {
                let data = {};
                try { data = JSON.parse(xhr.responseText || '{}'); } catch (e) { data = {}; }
                resolve({ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, data});
            };
            xhr.onerror = () => reject(new Error('The connection to the server was lost during the upload. Nothing was started; choose Start to try again.'));
            xhr.onabort = () => { const err = new Error('Upload cancelled. Nothing was started.'); err.cancelled = true; reject(err); };
            xhr.send(body);
        });
        return {promise, abort: () => xhr.abort()};
    };

    document.addEventListener('click', event => {
        const button = event.target.closest('[data-confirm-post]');
        if (!button) return;
        event.preventDefault();
        showConfirmModal(button.dataset.confirmMessage, () => {
            const form = document.createElement('form');
            form.method = 'post';
            form.action = button.dataset.confirmPost;
            const field = document.createElement('input');
            field.type = 'hidden';
            field.name = 'csrf_token';
            field.value = token;
            form.append(field);
            document.body.append(form);
            form.submit();
        });
    });
})();
