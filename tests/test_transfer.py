from collections import Counter

from scripts.evaluate_transfer import unseen


def test_transfer_excludes_repeated_urls_and_titles_and_freezes_frequency():
    pool = [{"text": "A  B", "url": "1"}]
    freq = Counter({"common": 9, "rare": 1})
    records = [{"raw_text": text, "source_url": url, "suggested_labels": ["common", "rare"]}
               for text, url in [("a b", "2"), ("C", "1"), ("D", "3"), ("d", "4"), ("E", "3")]]
    assert list(unseen(records, pool, freq)) == [("D", "rare")]
    assert freq == {"common": 9, "rare": 1}
