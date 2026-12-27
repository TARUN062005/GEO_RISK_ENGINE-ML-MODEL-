from scripts.evaluate_transfer import unseen


def test_transfer_excludes_repeated_urls_and_titles_and_retains_every_vote():
    pool = [{"text": "A  B", "url": "1"}]
    records = [{"raw_text": text, "source_url": url, "suggested_labels": ["common", "rare"]}
               for text, url in [("a b", "2"), ("C", "1"), ("D", "3"), ("d", "4"), ("E", "3")]]
    assert list(unseen(records, pool)) == [("D", ("common", "rare"))]
