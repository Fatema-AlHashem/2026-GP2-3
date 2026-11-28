/* Behavioral Assessment (advisory) - operator interface of Eyecept's behavioural learning layer.
 *
 * Adds one "Behavioral Assessment" section INSIDE the existing Level 2 / Level 3 alert pop-up and inside each alert
 * card on the Alerts page, plus the operator feedback controls. It never creates a notification of its own and
 * never changes the alert title, level, sound or buttons. If the layer is switched off or any request fails, the
 * pages behave exactly as before.
 */
(function () {
    'use strict';

    var API = '/behaviour';
    var EXPLANATION = "Eyecept's behavioral learning model learns from security operator feedback on previously " +
        "reviewed incidents to provide additional behavioral assessments for future alerts. These assessments " +
        "support security operator decisions and do not change the original security threat level or alert.";
    var FEEDBACK = [
        ['confirmed', 'Confirmed Alert', 'The detected behavior is genuinely security-relevant.',
            'Mark this alert as a Confirmed Alert?'],
        ['behavioral_false_positive', 'Behavioral False Positive',
            'The detected behavior happened, but it was harmless or authorized.',
            'Mark this alert as a Behavioral False Positive?'],
        ['uncertain', 'Uncertain', 'You cannot confidently tell whether the behavior is concerning. ' +
            'Uncertain feedback is never used to train the model.', 'Mark this alert as Uncertain?']
    ];
    var ERRORS = [
        ['no_behavior', 'The detected behavior did not happen (for example, no hand entered the region)'],
        ['wrong_region', 'The protected region is wrong'],
        ['wrong_person_or_hand', 'Wrong person or hand owner'],
        ['identity_uncertain', 'The identity is uncertain'],
        ['other', 'Other detection problem']
    ];
    var FILTERS = [['all', 'All'], ['unreviewed', 'Unreviewed'], ['reviewed', 'Reviewed'],
                   ['detection_error', 'Detection errors']];

    function el(tag, cls, text) {
        var node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text !== undefined && text !== null) node.textContent = text;
        return node;
    }

    function appendSeparator(node) {
        node.append(el('span', 'timestamp-separator', '·'), el('wbr'));
    }

    function appendTimestamp(node, value) {
        if (!value) return;
        value.split(' · ').forEach(function (part, index) {
            if (index) appendSeparator(node);
            node.appendChild(el('span', 'timestamp-part', part));
        });
    }

    function getJSON(url) {
        return fetch(url, {credentials: 'same-origin'}).then(function (r) { return r.json(); });
    }

    function postJSON(url, body) {
        return fetch(url, {
            method: 'POST', credentials: 'same-origin',
            headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})
        }).then(function (r) { return r.json(); });
    }

    /* ------------------------------------------------------------------ the section itself */
    function buildSection() {
        var section = el('div', 'ba-section');
        section.setAttribute('role', 'group');
        section.setAttribute('aria-label', 'Behavioral Assessment');
        var head = el('div', 'ba-head');
        head.appendChild(el('span', 'ba-heading', 'Behavioral Assessment'));
        var info = el('button', 'ba-info', 'ⓘ');
        info.type = 'button';
        info.setAttribute('aria-label', 'What is the Behavioral Assessment?');
        info.setAttribute('aria-expanded', 'false');
        var tip = el('div', 'ba-tip', EXPLANATION);
        tip.setAttribute('role', 'tooltip');
        info.addEventListener('click', function (event) {
            event.stopPropagation();
            var open = section.classList.toggle('ba-tip-open');
            info.setAttribute('aria-expanded', open ? 'true' : 'false');
        });
        head.appendChild(info);
        head.appendChild(tip);
        var title = el('div', 'ba-title');
        title.appendChild(el('span', 'ba-dot'));
        title.appendChild(el('span', 'ba-title-text', 'Preparing behavioral assessment...'));
        section.appendChild(head);
        section.appendChild(title);
        section.appendChild(el('div', 'ba-text', ''));
        section.setAttribute('aria-live', 'polite');
        return section;
    }

    function renderSection(section, view) {
        if (!view) { section.hidden = true; return; }
        section.hidden = false;
        section.setAttribute('data-state', view.state || '');
        section.setAttribute('data-outcome', view.outcome || '');
        section.querySelector('.ba-title-text').textContent = view.title || '';
        section.querySelector('.ba-text').textContent = view.text || '';
    }

    function settled(view) {
        return !view || view.state === 'available' || view.state === 'unavailable';
    }

    /* ------------------------------------------------------------------ pop-up on the monitoring page */
    function attachPopup() {
        var modal = document.getElementById('alertModal');
        if (!modal || typeof window.showAlert !== 'function') return;
        var box = modal.firstElementChild;
        var ok = box ? box.querySelector('button') : null;
        if (!box || !ok) return;
        var section = buildSection();
        section.id = 'alertBehaviorAssessment';
        section.hidden = true;
        box.insertBefore(section, ok);
        var timer = null, current = null, started = 0;

        function stop() {
            if (timer) { clearTimeout(timer); timer = null; }
            current = null;
            section.classList.remove('ba-tip-open');
        }

        function poll(id) {
            if (current !== id) return;
            getJSON(API + '/assessment?ids=' + id).then(function (data) {
                if (current !== id) return;
                if (!data || !data.enabled) { section.hidden = true; return; }
                var item = (data.items || {})[String(id)];
                var view = item ? item.assessment : null;
                renderSection(section, view);
                var age = Date.now() - started;
                // Level 3 needs the first second after the alert: keep checking until the assessment arrives.
                if (!settled(view) && age < 25000 && (view.state === 'analyzing' || age < 8000)) {
                    timer = setTimeout(function () { poll(id); }, 1000);
                }
            }).catch(function () { if (current === id) section.hidden = true; });
        }

        var originalShow = window.showAlert;
        window.showAlert = function (data) {
            var result = originalShow.apply(this, arguments);     // the alert itself is shown first, unchanged
            try {
                stop();
                var level = Number(data && data.level);
                if ((level === 2 || level === 3) && data.id) {
                    current = data.id;
                    started = Date.now();
                    renderSection(section, {state: 'analyzing', title: 'Preparing behavioral assessment...',
                                            text: 'Security alert is active.'});
                    poll(data.id);
                } else {
                    section.hidden = true;
                }
            } catch (error) { section.hidden = true; }
            return result;
        };
        var originalClose = window.closeAlert;
        if (typeof originalClose === 'function') {
            window.closeAlert = function () {
                stop();
                section.hidden = true;
                return originalClose.apply(this, arguments);
            };
        }
    }

    /* ------------------------------------------------------------------ Alerts page */
    var cards = [];            // {id, holder, card, section, setFeedback}
    var activeFilter = 'all';

    function applyFilter() {
        cards.forEach(function (c) {
            var label = c.holder.getAttribute('data-ba-label') || 'unreviewed';
            var show = activeFilter === 'all' ||
                (activeFilter === 'unreviewed' && label === 'unreviewed') ||
                (activeFilter === 'reviewed' && label !== 'unreviewed') ||
                (activeFilter === 'detection_error' && label === 'detection_error');
            if (c.card) c.card.style.display = show ? '' : 'none';
        });
    }

    function refreshAssessments() {
        if (!cards.length) return;
        getJSON(API + '/assessment?ids=' + cards.map(function (c) { return c.id; }).join(',')).then(function (data) {
            if (!data || !data.enabled) return;
            cards.forEach(function (c) {
                var item = (data.items || {})[String(c.id)];
                if (item) renderSection(c.section, item.assessment);
            });
        }).catch(function () {});
    }

    function reviewBlock(alertId, item, holder, onChange) {
        var wrap = el('div', 'ba-review');
        var row = el('div', 'ba-review-row');
        row.appendChild(el('span', null, 'Operator review'));
        var chip = el('span', 'ba-chip');
        row.appendChild(chip);
        wrap.appendChild(row);
        var reasonLine = el('div', 'ba-review-reason');
        reasonLine.hidden = true;
        wrap.appendChild(reasonLine);
        var buttons = el('div', 'ba-buttons');
        var message = el('div', 'ba-msg');
        message.hidden = true;

        function setFeedback(feedback) {
            var label = feedback ? feedback.label : 'unreviewed';
            holder.setAttribute('data-ba-label', label);
            chip.setAttribute('data-label', label);
            chip.textContent = feedback ? feedback.text : 'Unreviewed';
            if (label === 'detection_error') {
                reasonLine.textContent = (feedback.reason ? feedback.reason + '. ' : '') +
                    'Not used for learning. Choose an option below to correct this classification.';
                reasonLine.hidden = false;
            } else {
                reasonLine.hidden = true;
            }
            Array.prototype.forEach.call(buttons.children, function (b) {
                b.setAttribute('aria-pressed', b.getAttribute('data-label') === label ? 'true' : 'false');
            });
        }

        function send(label, reason) {
            Array.prototype.forEach.call(buttons.children, function (b) { b.disabled = true; });
            message.hidden = true;
            return postJSON(API + '/feedback', {alert_id: alertId, label: label, error_reason: reason})
                .then(function (data) {
                    if (!data || data.status !== 'ok') throw new Error('not saved');
                    setFeedback(data.item ? data.item.feedback : null);
                    if (onChange) onChange(label, data);
                })
                .catch(function () {
                    message.textContent = 'The feedback could not be saved. Please try again.';
                    message.hidden = false;
                })
                .then(function () {
                    Array.prototype.forEach.call(buttons.children, function (b) { b.disabled = false; });
                });
        }

        FEEDBACK.forEach(function (f) {
            var b = el('button', null, f[1]);
            b.type = 'button';
            b.title = f[2];
            b.setAttribute('data-label', f[0]);
            b.addEventListener('click', function () {
                window.showConfirmModal(f[3], function () {
                    send(f[0]);
                    window.bootstrap.Modal.getInstance(document.getElementById('confirmModal')).hide();
                });
            });
            buttons.appendChild(b);
        });
        wrap.appendChild(buttons);
        wrap.appendChild(message);

        var links = el('div', 'ba-links');
        var detailsLink = el('button', 'ba-link', 'Behavioral details');
        detailsLink.type = 'button';
        var errorLink = el('button', 'ba-link', 'Report a detection error');
        errorLink.type = 'button';
        errorLink.title = 'Use this when the system detected something that did not happen. The alert stays in ' +
            'the list, labeled Detection Error, and is not used as a harmless behavior example.';
        links.appendChild(detailsLink);
        links.appendChild(errorLink);
        wrap.appendChild(links);

        var errorBox = el('div', 'ba-error-box');
        errorBox.hidden = true;
        errorBox.appendChild(el('div', null, 'What went wrong with the detection?'));
        var select = el('select');
        select.setAttribute('aria-label', 'Detection problem');
        ERRORS.forEach(function (e) {
            var option = el('option', null, e[1]);
            option.value = e[0];
            select.appendChild(option);
        });
        var confirm = el('button', null, 'Mark as Detection Error');
        confirm.type = 'button';
        errorBox.appendChild(select);
        errorBox.appendChild(confirm);
        errorBox.appendChild(el('div', 'ba-error-note', 'The alert, its evidence and its threat level stay unchanged. ' +
            'You can correct this later with the buttons above.'));
        wrap.appendChild(errorBox);
        errorLink.addEventListener('click', function () { errorBox.hidden = !errorBox.hidden; });
        confirm.addEventListener('click', function () {
            send('detection_error', select.value).then(function () { errorBox.hidden = true; });
        });

        var details = el('div', 'ba-details');
        details.hidden = true;
        wrap.appendChild(details);
        detailsLink.addEventListener('click', function () {
            if (!details.hidden) { details.hidden = true; return; }
            details.hidden = false;
            details.textContent = 'Loading...';
            getJSON(API + '/details/' + alertId).then(function (data) {
                details.textContent = '';
                var list = el('dl');
                (data.lines || []).forEach(function (line) {
                    list.appendChild(el('dt', null, line[0]));
                    list.appendChild(el('dd', null, line[1]));
                });
                (data.feedback || []).forEach(function (f, i) {
                    list.appendChild(el('dt', null, i === 0 ? 'Feedback history' : ''));
                    var entry = el('dd');
                    if (f.created_at_display) {
                        appendTimestamp(entry, f.created_at_display);
                        appendSeparator(entry);
                    }
                    entry.append(f.text + (f.reason ? ' (' + f.reason + ')' : ''));
                    list.appendChild(entry);
                });
                details.appendChild(list);
            }).catch(function () { details.textContent = 'Behavioral details are unavailable.'; });
        });

        setFeedback(item ? item.feedback : null);
        return wrap;
    }

    function statusLine(level, s) {
        var c = s.counts || {};
        var name = level === '3' ? 'Level 3 (hand in protected region)' : 'Level 2 (prolonged attention)';
        var line = el('li', null, name + ': ');
        if (s.active) {
            line.append('model version ' + s.active.version + ' is active (trained ');
            appendTimestamp(line, s.active.trained_at_display);
            line.append(' from ' + (s.active.n_confirmed + s.active.n_harmless) + ' reviewed alerts). ');
        } else {
            line.append('learning in progress. ');
        }
        var text = s.usable + ' of ' + s.required.total + ' usable reviewed alerts (' + (c.usable_confirmed || 0) +
            ' confirmed, ' + (c.usable_harmless || 0) + ' behavioral false positives; at least ' +
            s.required.per_class + ' of each are needed).';
        if (c.uncertain) text += ' Uncertain: ' + c.uncertain + ' (not used for training).';
        if (c.detection_error) text += ' Detection errors: ' + c.detection_error + ' (not used for training).';
        if (!s.active && s.latest && s.latest.status === 'invalidated') {
            text += ' The previous model was withdrawn because feedback it had learned from was corrected.';
        } else if (!s.active && s.latest && s.latest.status === 'rejected') {
            text += ' The last training attempt was not accurate enough to be used.';
        }
        line.append(text);
        return line;
    }

    function attachStatus() {
        var box = document.getElementById('baStatus');
        if (!box) return null;
        function load(note) {
            getJSON(API + '/status').then(function (data) {
                if (!data || !data.enabled) { box.hidden = true; return; }
                box.hidden = false;
                box.textContent = '';
                var head = el('div', 'ba-status-head');
                head.appendChild(el('strong', null, 'Behavioral learning'));
                var retrain = el('button', 'ba-retrain', 'Retrain now');
                retrain.type = 'button';
                retrain.title = 'Train the behavioral model again from all reviewed alerts.';
                retrain.addEventListener('click', function () {
                    retrain.disabled = true;
                    postJSON(API + '/retrain', {}).then(function (result) {
                        var r3 = (result.results || {})['3'] || {};
                        var r2 = (result.results || {})['2'] || {};
                        var say = function (r) {
                            return r.trained ? (r.accepted ? 'new model version ' + r.version + ' is active'
                                : 'trained, but not accurate enough to be used')
                                : (r.reason || 'not trained');
                        };
                        refreshAssessments();
                        load('Level 3: ' + say(r3) + '. Level 2: ' + say(r2) + '.');
                    }).catch(function () { load('Retraining failed.'); });
                });
                head.appendChild(retrain);
                box.appendChild(head);
                var list = el('ul');
                ['3', '2'].forEach(function (level) {
                    if (data.levels && data.levels[level]) list.appendChild(statusLine(level, data.levels[level]));
                });
                box.appendChild(list);
                box.appendChild(el('div', 'ba-note', 'Assessments are advisory. They never change an alert or its threat level.' +
                    (data.mode === 'shadow' ? ' Shadow mode: assessments are recorded but not displayed.' : '')));
                if (note) box.appendChild(el('div', 'ba-note', note));
                if (cards.length) {
                    var filter = el('div', 'ba-filter');
                    filter.setAttribute('role', 'group');
                    filter.setAttribute('aria-label', 'Show alerts');
                    filter.appendChild(el('span', null, 'Show:'));
                    FILTERS.forEach(function (f) {
                        var b = el('button', null, f[1]);
                        b.type = 'button';
                        b.setAttribute('data-filter', f[0]);
                        b.setAttribute('aria-pressed', f[0] === activeFilter ? 'true' : 'false');
                        b.addEventListener('click', function () {
                            activeFilter = f[0];
                            Array.prototype.forEach.call(filter.querySelectorAll('button'), function (x) {
                                x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
                            });
                            applyFilter();
                        });
                        filter.appendChild(b);
                    });
                    box.appendChild(filter);
                }
            }).catch(function () { box.hidden = true; });
        }
        return load;
    }

    function attachAlertsPage() {
        var holders = document.querySelectorAll('[data-ba-alert]');
        var reloadStatus = attachStatus();
        if (!holders.length) { if (reloadStatus) reloadStatus(); return; }
        var ids = Array.prototype.map.call(holders, function (h) { return h.getAttribute('data-ba-alert'); });
        getJSON(API + '/assessment?ids=' + ids.join(',')).then(function (data) {
            if (!data || !data.enabled) return;            // layer off: the page keeps its original buttons
            Array.prototype.forEach.call(holders, function (holder) {
                var id = holder.getAttribute('data-ba-alert');
                var item = (data.items || {})[id] || null;
                var content = holder.closest('.alert-content') || holder.parentNode;
                var legacy = content ? content.querySelector('.ba-legacy') : null;
                if (legacy) legacy.style.display = 'none';   // replaced by the feedback options
                var section = buildSection();
                renderSection(section, item ? item.assessment : null);
                holder.appendChild(section);
                var entry = {id: Number(id), holder: holder, card: holder.closest('.alert-card'), section: section};
                cards.push(entry);
                holder.appendChild(reviewBlock(Number(id), item, holder, function (label, response) {
                    if (response && response.model_withdrawn) refreshAssessments();
                    // training runs in the background: show its result shortly afterwards
                    setTimeout(function () { refreshAssessments(); if (reloadStatus) reloadStatus(); }, 1500);
                    if (reloadStatus) reloadStatus();
                    applyFilter();
                }));
                var view = item ? item.assessment : null;
                if (view && view.state === 'analyzing') {      // a very recent alert: refresh once it is assessed
                    var tries = 0;
                    var again = function () {
                        getJSON(API + '/assessment?ids=' + id).then(function (d) {
                            var v = ((d.items || {})[id] || {}).assessment;
                            renderSection(section, v);
                            if (!settled(v) && ++tries < 20) setTimeout(again, 1500);
                        });
                    };
                    setTimeout(again, 1500);
                }
            });
            if (reloadStatus) reloadStatus();
        }).catch(function () { /* keep the page as it was */ });
    }

    document.addEventListener('click', function () {
        Array.prototype.forEach.call(document.querySelectorAll('.ba-section.ba-tip-open'), function (s) {
            s.classList.remove('ba-tip-open');
        });
    });

    function start() {
        try { attachPopup(); } catch (error) { /* pop-up stays as it was */ }
        try { attachAlertsPage(); } catch (error) { /* page stays as it was */ }
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
