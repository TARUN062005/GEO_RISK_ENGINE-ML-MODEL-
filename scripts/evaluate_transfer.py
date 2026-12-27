"""Historical split retired. Retain the duplicate filter without resolving votes."""


def normalize(text):
    return " ".join(text.casefold().split())


def unseen(records, original):
    known = {normalize(r["text"]) for r in original}
    urls = {r["url"] for r in original}
    for r in records:
        title = normalize(r["raw_text"])
        if title in known or r["source_url"] in urls:
            continue
        known.add(title)
        urls.add(r["source_url"])
        yield r["raw_text"], tuple(r["suggested_labels"])


if __name__ == "__main__":
    raise SystemExit("Use the frozen split after human review.")
