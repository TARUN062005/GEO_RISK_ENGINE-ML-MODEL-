from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


def provider_time(value):
    """Accept RFC 2822, ISO 8601, and compact GDELT UTC timestamps."""
    if not isinstance(value, str) or not value.strip():
        return None
    for parse in (datetime.fromisoformat, parsedate_to_datetime,
                  lambda s: datetime.strptime(s, "%Y%m%d%H%M%S")):
        try:
            dt = parse(value.strip().replace("Z", "+00:00"))
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            continue
    return None
