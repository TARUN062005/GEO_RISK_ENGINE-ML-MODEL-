from datetime import datetime, timezone, timedelta


def _is_valid_raw_event(ev: dict) -> bool:
    """Reject malformed or stale source records before verification/ML."""
    text = (ev.get("text") or "").strip()
    if len(text) < 20:
        return False
    url = ev.get("source_url") or ""
    if url and not (url.startswith("http://") or url.startswith("https://")):
        return False
    published_at = ev.get("published_at")
    if not isinstance(published_at, datetime):
        return False
    from config.settings import MAX_EVENT_AGE_HOURS
    if published_at.tzinfo is None:
        published_at = published_at.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - published_at
    return timedelta(0) <= age <= timedelta(hours=MAX_EVENT_AGE_HOURS)
