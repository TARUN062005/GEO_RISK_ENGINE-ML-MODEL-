import json
import pytest
from scripts import blind_review as blind


def test_export_blind(tmp_path, monkeypatch, capsys):
    path = tmp_path/"events.jsonl"
    with path.open("w") as f:
        for i in range(601):
            f.write(json.dumps(dict(split="train" if i < 600 else "test", group=str(i),
                                    raw_text="Headline", votes={"hidden": 1}))+"\n")
    (tmp_path/"report.json").write_text(json.dumps({"snapshot": blind.digest(path)}))
    blind.export(tmp_path)
    records = list(blind.rows(tmp_path/blind.QUEUE))
    assert {r["item"] for r in records} == {str(i) for i in range(600)}
    assert all(set(r) == {"item", "headline"} for r in records)
    monkeypatch.setattr("builtins.input", lambda _: "q")
    blind.run(tmp_path, "A", "example", 1)
    assert "hidden" not in capsys.readouterr().out
    assert not (tmp_path/"review-A.jsonl").exists()
    with pytest.raises(FileExistsError):
        blind.export(tmp_path)
    (tmp_path/blind.QUEUE).write_text("")
    with pytest.raises(ValueError, match="changed"):
        blind.run(tmp_path, "A", "example", 1)


def test_constraints_and_agreement():
    for answer in ("safe,conflict no none none unknown", "unknown yes none unknown active",
                   "protest no sea delay active", "conflict yes road delay invalid"):
        with pytest.raises(ValueError):
            blind.parse(answer)
    response = blind.parse("conflict,protest yes sea,road delay active")
    assert response["modes"] == ["road", "sea"]
    assert blind.agreement({}, {})["paired"] == 0
    report = blind.agreement({"x": response}, {"x": dict(response, effect="unknown")})
    assert report["exact"]["labels"] == 1 and report["exact"]["effect"] == 0
    assert report["needs_resolution"] == ["x"]
