"""Format Eyecept's local wall-clock timestamps for display."""
import re
from datetime import date


_TIMESTAMP = re.compile(
    r'(?P<date>\d{4}-\d{2}-\d{2})?'
    r'(?:(?(date)[ T])(?P<hour>[01]\d|2[0-3]):(?P<minute>[0-5]\d)'
    r'(?P<seconds>:[0-5]\d(?:\.\d+)?)?)?'
)
_MONTHS = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')


def timestamp_parts(value, *, seconds=False):
    """Format each component of a local wall-clock timestamp."""
    if not value:
        return ()
    if not isinstance(value, str):
        return (value,)
    stamp = _TIMESTAMP.fullmatch(value)
    if stamp is None:
        return (value,)
    parts = []
    if stamp['date']:
        try:
            day = date.fromisoformat(stamp['date'])
        except ValueError:
            return (value,)
        parts.append(f'{_MONTHS[day.month - 1]} {day.day}, {day.year}')
    if stamp['hour']:
        hour = int(stamp['hour'])
        period = 'AM' if hour < 12 else 'PM'
        precision = (stamp['seconds'] or '') if seconds else ''
        parts.append(f"{hour % 12 or 12}:{stamp['minute']}{precision} {period}")
    return tuple(parts)


def display_timestamp(value, *, seconds=False):
    if not isinstance(value, str):
        return value
    return ' · '.join(timestamp_parts(value, seconds=seconds))
