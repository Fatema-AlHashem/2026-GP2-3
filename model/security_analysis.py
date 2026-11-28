"""Read-only aggregate analysis of operational Eyecept records."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
import re
import sqlite3
from display_time import display_timestamp
from .evidence import safe_file


RIYADH = timezone(timedelta(hours=3))
FEEDBACK = ('confirmed', 'behavioral_false_positive', 'uncertain')
# Operator reported a wrong detection (behaviour_learning feedback). It is not a behavioural classification.
DETECTION_ERROR = 'detection_error'
HAND = 'Hand entering a protected region'
ATTENTION = 'Prolonged attention'
REPEATS = 'Repeated appearances'
LEGACY_ENTRY = re.compile(r'^Hand entered ROI - (?:interaction #(\d+) - confirmed inside )?0(?:\.0+)? sec$', re.I)
RUN = re.compile(r'^roi_(\d+_\d+_[a-f0-9]+)_\d+_\d+\.', re.I)
UNRESOLVED = re.compile(r'^(Unconfirmed track|Unattributed|Uncertain Person)\b', re.I)
SOURCE_COLUMNS = {
    'analysis_feedback': {'alert_id', 'status'},
    'analysis_occurrences': {'occurrence_id', 'identity_scope', 'person_id', 'identity_state',
                             'camera_id', 'camera_name', 'observed_at', 'last_seen', 'highest_level',
                             'is_return', 'alert_id'},
}


def recorded_behavior(alert):
    """New alerts represent transitions. Legacy escalations of one entry are excluded."""
    reason = alert['reason'] or ''
    if reason.endswith(' - Level 3 Alarm: hand entered protected ROI'):
        return HAND, alert['id']
    if re.search(r' - Level 2 Notify: [\d.]+s cumulative ROI attention after Watch$', reason):
        return ATTENTION, alert['id']
    match = LEGACY_ENTRY.fullmatch(reason)
    if match and alert['level'] == 1:
        run = RUN.match(Path(alert['snapshot_path'] or '').name)
        if run and match[1]:
            return HAND, (run[1], match[1])
        return HAND, alert['id']
    return None


def feedback_statuses(conn, tables, alerts, start, end):
    """Optional view has one current status per alert. Conflicting values stay unknown."""
    if 'analysis_feedback' not in tables:
        return None
    latest = defaultdict(set)
    for row in conn.execute("""
        SELECT f.alert_id, f.status FROM analysis_feedback f JOIN alerts a ON a.id=f.alert_id
        WHERE a.created_at BETWEEN ? AND ?
    """, (start, end)):
        latest[row[0]].add(row[1])
    counts = Counter(dict.fromkeys((*FEEDBACK, 'unreviewed', 'legacy', 'unknown', DETECTION_ERROR), 0))
    for alert in alerts:
        values = latest.get(alert['id'], set())
        status = next(iter(values)) if len(values) == 1 else None
        if status not in FEEDBACK and status != DETECTION_ERROR:
            if values and values != {'unreviewed'}:
                status = 'unknown'
            else:
                status = 'legacy' if alert['false_positive'] else 'unreviewed'
        alert['feedback'] = status
        counts[status] += 1
    return counts


def evidence(root, stored, directory):
    path = safe_file(root, 'snapshot' if directory == 'snapshots' else 'clip', stored)
    return path.name if path else None


def alert_observation(alert, root):
    # The identity on a visit comes from its verified occurrence. Show the behavior
    # portion of the reason so a provisional label cannot imply a confirmed person.
    reason = re.sub(r'^(?:Person \d+|Unconfirmed track \S+|Uncertain Person \d+|'
                    r'Unattributed(?: \(owner not confirmed\)| hand \S+)) - ',
                    '', alert['reason'] or '', flags=re.I)
    return dict(time=alert['created_at'], camera=alert['camera_name'], level=alert['level'],
                alert_id=alert['id'], reason=reason,
                snapshot=evidence(root, alert['snapshot_path'], 'snapshots'),
                clip=evidence(root, alert['clip_path'], 'clips'))


def appearance_history(conn, tables, alerts, start, end, root):
    """Read a qualified occurrence once, even when it has several associated alerts.

    The producer supplies gallery-scoped IDs and a stable key per qualifying visit.
    Separate unresolved visits have separate keys. Mixed identity evidence stays unresolved.
    """
    available = 'analysis_occurrences' in tables
    by_alert = {alert['id']: alert for alert in alerts}
    people = {}
    uncertain = []
    linked = set()
    if available:
        rows = conn.execute("""
            SELECT * FROM analysis_occurrences o WHERE observed_at BETWEEN ? AND ?
             AND NOT EXISTS (SELECT 1 FROM alerts a WHERE a.id=o.alert_id AND a.status='Archived')
             ORDER BY occurrence_id, observed_at, alert_id
        """, (start, end))
        for _, group in groupby(rows, key=lambda row: row['occurrence_id'] or object()):
            visit = list(group)
            first = visit[0]
            ids = {(r['identity_scope'], r['person_id']) for r in visit}
            verified = (first['occurrence_id'] and len(ids) == 1 and first['identity_scope']
                        and first['person_id'] not in (None, '')
                        and all(r['identity_state'] == 'verified' for r in visit))
            events = []
            for aid in dict.fromkeys(r['alert_id'] for r in visit):
                if aid in by_alert and not (verified and UNRESOLVED.match(by_alert[aid]['reason'] or '')):
                    events.append(alert_observation(by_alert[aid], root))
                    linked.add(aid)
            item = dict(time=first['observed_at'], camera=first['camera_name'] or 'Camera name unavailable',
                        alerts=events, level=max((r['highest_level'] for r in visit
                                                  if r['highest_level'] is not None), default=None))
            for field, directory in [('snapshot_path', 'snapshots'), ('clip_path', 'clips')]:
                item[field] = evidence(root, first[field], directory) if field in first.keys() else None
            item['behavior'] = first['behavior'] if 'behavior' in first.keys() else None
            if not verified:
                uncertain.append(item)
                continue
            key = next(iter(ids))
            person = people.setdefault(key, dict(person_id=key[1], scope=key[0], visits=[], cameras=set(),
                                                  level=None, last_seen='', returns=0))
            person['visits'].append(item)
            if first['camera_id'] is not None:
                person['cameras'].add(first['camera_id'])
            if item['level'] is not None:
                person['level'] = max(person['level'] or 0, item['level'])
            person['returns'] += int(first['is_return'] == 1)
            person['last_seen'] = max(person['last_seen'], max(
                r['last_seen'] if r['last_seen'] and r['last_seen'] <= end else r['observed_at'] for r in visit))
    for aid, alert in by_alert.items():
        if aid not in linked and UNRESOLVED.match(alert['reason'] or ''):
            uncertain.append(dict(time=alert['created_at'], camera=alert['camera_name'], level=alert['level'],
                                  alerts=[alert_observation(alert, root)]))
    for person in people.values():
        person['visits'].sort(key=lambda v: v['time'], reverse=True)
    recurring = sorted((p for p in people.values() if len(p['visits']) > 1),
                       key=lambda p: (-len(p['visits']), str(p['person_id']), p['scope']))
    return recurring, sorted(uncertain, key=lambda v: v['time'], reverse=True), (
        sum(p['returns'] for p in people.values()) if available else None)


def severity_counts(rows):
    levels = Counter(row['level'] for row in rows)
    total = sum(levels.values())
    return dict(total=total, high=levels[3], medium=levels[2], low=levels[1],
                other=total-levels[3]-levels[2]-levels[1])


def peak_period(rows):
    if not rows:
        return None
    dates = Counter()
    hours = defaultdict(list)
    intervals = defaultdict(list)
    for row in rows:
        stamp = row['created_at']
        dates[stamp[:10]] += 1
        hours[int(stamp[11:13])].append(row)
        intervals[stamp[:13]].append(row)
    # Earliest local date/hour wins a tie; cameras sharing the maximum are all named.
    day = min(dates, key=lambda date: (-dates[date], date))
    interval = min(intervals, key=lambda slot: (-len(intervals[slot]), slot))
    peak = intervals[interval]
    counts = severity_counts(peak)
    severities = {'High-risk': counts['high'], 'Medium-risk': counts['medium'],
                  'Level 1': counts['low'], 'Other levels': counts['other']}
    top = [label for label, n in severities.items() if n == max(severities.values())]
    if len(top) > 1:
        insight = f"{' and '.join(top).capitalize()} tied for the largest share."
    else:
        insight = ('Other levels accounted for the largest share.' if top[0] == 'Other levels'
                   else f'{top[0]} alerts accounted for the largest share.')
    cameras = Counter(row['camera_id'] for row in peak)
    largest = max(cameras.values())
    leaders = sorted({row['camera_label'] for row in peak if cameras[row['camera_id']] == largest})
    stamp = datetime.strptime(interval, '%Y-%m-%d %H')
    hour_start = display_timestamp(stamp.strftime('%H:%M'))
    hour_end = display_timestamp((stamp + timedelta(hours=1)).strftime('%H:%M'))
    hourly = [severity_counts(hours[h]) for h in range(24)]
    weekday = datetime.fromisoformat(day).strftime('%A')
    return dict(**counts, day=day, weekday=weekday, day_total=dates[day], date=interval[:10],
                hour=f'{hour_start}–{hour_end}',
                cameras=', '.join(leaders), leader_count=len(leaders), insight=insight,
                hourly=hourly, has_other=any(h['other'] for h in hourly), maximum=max(h['total'] for h in hourly),
                high_pct=round(100 * counts['high']/counts['total'], 1),
                medium_pct=round(100 * counts['medium']/counts['total'], 1))


def build_report(conn, days, camera, root, now=None):
    conn.row_factory = sqlite3.Row
    now = (now or datetime.now(RIYADH)).astimezone(RIYADH)
    start = (now.date() - timedelta(days=days-1)).isoformat() + ' 00:00:00'
    end = now.strftime('%Y-%m-%d %H:%M:%S')
    conn.execute('BEGIN')
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    for source, required in SOURCE_COLUMNS.items():
        if source in tables:
            try:
                columns = {r['name'] for r in conn.execute(f'PRAGMA table_info({source})')}
            except sqlite3.OperationalError:
                columns = set()
            if not required <= columns:
                tables.remove(source)
    names = {row[0]: row[1] for row in conn.execute('SELECT id, name FROM cameras')}
    historical_names = {}
    historic = "NULL"
    if 'analysis_camera_names' in tables:
        historical_names = dict(conn.execute("""
            SELECT camera_id, name FROM analysis_camera_names ORDER BY camera_id, first_alert_id
        """))
        historic = """(SELECT h.name FROM analysis_camera_names h WHERE h.camera_id=a.camera_id
                       AND h.first_alert_id<=a.id ORDER BY h.first_alert_id DESC LIMIT 1)"""
    alerts = [dict(row) for row in conn.execute(f"""
        SELECT a.id, a.level, a.false_positive, a.camera_id, a.created_at, a.reason,
               a.snapshot_path, a.clip_path, COALESCE({historic}, c.name) AS camera_name
        FROM alerts a LEFT JOIN cameras c ON c.id=a.camera_id
        WHERE a.status IS NOT 'Archived' AND a.created_at BETWEEN ? AND ? ORDER BY a.created_at, a.id
    """, (start, end))]
    counts = severity_counts(alerts)
    feedback = feedback_statuses(conn, tables, alerts, start, end)
    grouped = defaultdict(list)
    behaviors = set()
    for row in alerts:
        cid = row['camera_id']
        row['camera_name'] = row['camera_name'] or (f'Camera #{cid}' if cid is not None else 'Unknown camera')
        row['camera_label'] = f"{row['camera_name']} · #{cid}" if cid is not None else row['camera_name']
        grouped[cid].append(row)
        event = recorded_behavior(row)
        if event:
            behaviors.add(event)
    cameras = []
    options = {str(cid): f'{name} · #{cid}' for cid, name in names.items()}
    for cid, rows in grouped.items():
        key = str(cid) if cid is not None else 'unknown'
        archived = cid in historical_names and cid not in names
        unregistered = cid is not None and cid not in names and not archived
        name = names.get(cid, historical_names.get(cid, rows[-1]['camera_name']))
        history = list(dict.fromkeys(r['camera_name'] for r in rows if r['camera_name'] != name))
        cameras.append(dict(key=key, name=name, history=history, archived=archived, unregistered=unregistered, **severity_counts(rows),
                            false_positives=sum(r.get('feedback') == FEEDBACK[1] for r in rows)
                            if feedback is not None else None))
        label = f'{name} · #{cid}' if cid is not None else name
        options.setdefault(key, label + (' (archived)' if archived else ''))
    cameras.sort(key=lambda c: (-c['total'], c['name'].casefold(), c['key']))
    people, uncertain, returns = appearance_history(conn, tables, alerts, start, end, root)
    frequencies = Counter(category for category, _ in behaviors)
    if returns is not None:
        frequencies[REPEATS] = returns
    if behaviors:
        frequencies.setdefault(HAND, 0)
        frequencies.setdefault(ATTENTION, 0)
    behavior_rows = sorted(frequencies.items(), key=lambda pair: (-pair[1], pair[0]))
    overall_peak = peak_period(alerts)
    leader_names = [f"{c['name']} (#{c['key']})" if c['key'] != 'unknown' else c['name']
                    for c in cameras if c['total'] == cameras[0]['total']]
    summary = 'No alerts for the selected period.'
    if alerts:
        summary = (f"{counts['total']} alerts recorded, including {counts['high']} high-risk and "
                   f"{counts['medium']} medium-risk. " + ', '.join(leader_names) +
                   f" recorded the most alerts ({cameras[0]['total']}). "
                   f"The busiest hour was {display_timestamp(overall_peak['date'])} at {overall_peak['hour']}.")
    if camera not in options:
        camera = 'all'
    selected = alerts if camera == 'all' else grouped[None if camera == 'unknown' else int(camera)]
    return dict(days=days, start=start[:10], end=end[:10], counts=counts, feedback=feedback,
                legacy=sum(bool(a['false_positive']) for a in alerts) if feedback is None else feedback['legacy'],
                cameras=cameras, options=sorted(options.items(), key=lambda item: item[1].casefold()),
                camera=camera, peak=overall_peak if camera == 'all' else peak_period(selected), summary=summary,
                people=people, uncertain=uncertain, tracking=returns is not None, behaviors=behavior_rows)
