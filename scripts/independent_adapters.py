"""Official sources. A category is a review suggestion, never a verified label."""
from datetime import datetime
from html import unescape
import json
import re
from urllib.parse import urljoin

from scripts import fetch_incident_advisories as feeds

PIRACY = re.compile(r"piracy|pirates?\b|robbery|hijack|boarding|abduction of crew", re.I)
SHIPPING = re.compile(r"closure|closed to|suspension|suspended|disruption|blocked|navigation hazard", re.I)


def maritime(text):
    if PIRACY.search(text):
        return "piracy"
    if SHIPPING.search(text):
        return "shipping"
    return None


def easa(body):
    for record in feeds.entries(body):
        yield "airspace" if re.search(r"airspace|flight information region", record[0] or "", re.I) else None, record


def ukmto(body):
    data = json.loads(body)
    if not isinstance(data, list) or not any(isinstance(x, dict) and "incidentIssuer" in x for x in data):
        raise ValueError("Unexpected UKMTO response")
    for item in data:
        if not isinstance(item, dict) or item.get("incidentIssuer") != "UKMTO":
            yield None, ()
            continue
        details = " ".join(str(item.get("otherDetails") or "").split())
        kind = str(item.get("incidentTypeName") or "")
        category = maritime(kind) or maritime(details)
        # Preserve the issued heading or opening sentence, never synthesize a title.
        lines = str(item.get("otherDetails") or "").strip().splitlines()
        heading = lines[0].strip() if lines else ""
        if not re.match(r"UKMTO\s+(WARNING|ADVISORY)\b", heading, re.I):
            heading = re.split(r"(?<=[.!?])\s+", details, maxsplit=1)[0]
        link = item.get("pdf")
        if not isinstance(link, str) or not link.startswith("https://www.ukmto.org/"):
            link = None
        yield category, (heading, link, item.get("utcDateCreated"), item.get("sitecoreId"))


def issue_day(title):
    match = re.search(r"(?<!\d)(\d{1,2}\s+[a-z]{3,9}\s+(?:20)?\d\d)\b", title, re.I)
    if match:
        for fmt in ("%d %b %Y", "%d %B %Y", "%d %b %y", "%d %B %y"):
            try:
                return datetime.strptime(match[1], fmt).date().isoformat()
            except ValueError:
                continue
    return None


def recaap(body):
    html = body.decode("utf8")
    for match in re.finditer(r'<a\b[^>]*href=["\'](/resources/ck/files/alerts/[^"\']+)["\'][^>]*>(.*?)</a>', html, re.S | re.I):
        label = re.search(r'<p[^>]*class=["\']report-title["\'][^>]*>(.*?)</p>', match[2], re.S | re.I)
        if not label:
            yield None, ()
            continue
        title = " ".join(unescape(re.sub("<[^>]+>", "", label[1])).split())
        link = urljoin("https://www.recaap.org", unescape(match[1])).replace(" ", "%20")
        yield maritime(title), (title, link, issue_day(title), link)


ADAPTERS = {
    "easa": ("EASA", "https://www.easa.europa.eu/en/domains/air-operations/czibs/feed.xml", easa),
    "ukmto": ("UKMTO", "https://sccd.royalnavy.mod.uk/api/ukmto/all", ukmto),
    "recaap": ("ReCAAP ISC", "https://www.recaap.org/alerts", recaap),
}
