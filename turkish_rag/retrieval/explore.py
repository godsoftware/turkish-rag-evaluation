"""Build an offline explorable evidence appendix with no external dependencies."""
from pathlib import Path
from .prepare import audit, load, SIZES, OUT
import csv
import json


def build():
    docs, queries, _ = audit()
    runs = load(OUT / "top5.jsonl")
    with (OUT / "per_question.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(runs) == 522
    ids = set()
    for r, m in zip(runs, rows):
        assert all(str(r[k]) == m[k] for k in ("qid", "method", "size"))
        r.update(rank=int(m["rank"]), status=m["status"])
        ids.update(r["chunks"])
    data = dict(runs=runs, questions=queries,
                docs={d["_id"]:[d["title"],d["url"]] for d in docs},
                chunks={c["id"]:[c["doc"],c["text"]] for s in SIZES
                        for c in load(OUT / f"chunks_{s}.jsonl") if c["id"] in ids})
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
    (OUT / "incele.html").write_text(template.replace("/*DATA*/null", payload),encoding="utf8")


if __name__ == "__main__":
    build()
