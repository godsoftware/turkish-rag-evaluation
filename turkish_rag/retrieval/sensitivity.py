"""Post hoc matched-budget and ranking-depth analyses. No encoder or generator calls."""
import json
import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from .prepare import SIZES, CACHE, OUT, audit, words, load, digest
from .evaluate import dense_scores, fuse, paired_intervals, METHODS

CAPS = (512, 1024, 2560)
DEPTHS = (1, 3, 5, 10, 20)
DEST = OUT / "sensitivity"


def prefix(lengths, cap):
    # Keep whole passages in strict rank order. Never skip an expensive passage.
    return int(np.searchsorted(np.cumsum(lengths), cap, side="right"))


def experiment():
    faiss.omp_set_num_threads(2)
    _, qs, _ = audit()
    meta = json.loads((OUT / "audit.json").read_text())
    baseline = pd.read_csv(OUT / "per_question.csv").set_index(["size", "method", "qid"])
    stored = {(r["size"], r["method"], r["qid"]): r["chunks"] for r in load(OUT / "top5.jsonl")}
    assert len(stored) == len(baseline) == 522
    qvectors = np.load(CACHE / "questions.npy")
    rows = []
    for size in SIZES:
        path = OUT / f"chunks_{size}.jsonl"
        assert digest(path) == meta["sizes"][str(size)]["sha256"]
        chunks = load(path)
        lengths = np.array([c["tokens"] for c in chunks])
        bm = BM25Okapi([words(c["text"]) for c in chunks], k1=1.5, b=0.75, epsilon=0.25)
        dense = dense_scores(np.load(CACHE / f"chunks_{size}.npy"), qvectors)
        for q, d in zip(qs, dense, strict=True):
            sparse = bm.get_scores(words(q["text"]))
            gold = np.array([c["doc"] == q["doc"] and q["answer_span"] in c["text"] for c in chunks])
            for method, scores in zip(METHODS, (sparse, d, fuse(sparse,d)), strict=True):
                order = np.argsort(-scores, kind="stable")
                key = (size,method,q["_id"])
                assert [chunks[i]["id"] for i in order[:5]] == stored[key]
                idx = np.flatnonzero(gold[order])
                first = int(idx[0]+1) if len(idx) else 0
                assert first == baseline.loc[key, "rank"]
                ordered = lengths[order]
                for cap in CAPS:
                    k = prefix(ordered,cap)
                    cost = int(ordered[:k].sum())
                    assert 1 <= k and cost <= cap and (k == len(order) or cost + ordered[k] > cap)
                    hit = int(any(gold[order[:k]]))
                    assert hit == int(0 < first <= k)
                    rows.append(dict(size=size, method=method, qid=q["_id"], doc=q["doc"],
                                     cap=cap, passages=k, used=cost, hit=hit, first=first))
    df = pd.DataFrame(rows)
    assert len(df) == 522 * len(CAPS)
    assert not df.duplicated(["qid","size","method","cap"]).any()
    assert df.groupby(["qid","size","method"]).hit.apply(lambda x: x.is_monotonic_increasing).all()
    DEST.mkdir(exist_ok=True)
    df.to_csv(DEST / "budget_queries.csv", index=False)
    stats = df.groupby(["cap","method","size"]).agg(n=("qid","size"), hits=("hit","sum"),
              recall=("hit","mean"), mean_tokens=("used","mean"), mean_k=("passages","mean"))
    stats.to_csv(DEST / "budget_summary.csv",float_format="%.6f")
    pairs = []
    for cap, frame in df.groupby("cap"):
        # Reuse the same article-level paired bootstrap with a budget-hit outcome.
        pairs.append(paired_intervals(frame.rename(columns={"hit":"hit5"})).assign(cap=cap))
    pd.concat(pairs).to_csv(DEST / "budget_pairs.csv",index=False,float_format="%.6f")
    b = baseline.reset_index()
    for k in DEPTHS:
        b[f"hits_{k}"] = b["rank"].between(1,k).astype(int)
    assert (b.hits_5 == b.hit5).all()
    curve = b.groupby(["method","size"])[[f"hits_{k}" for k in DEPTHS]].sum()
    curve.to_csv(DEST / "depth.csv")
    print(stats.to_string(),curve.to_string(),sep="\n")
    coverage = b.groupby("qid").hit5.sum().rename("settings_with_hit")
    coverage.to_csv(DEST / "coverage.csv")
    print(coverage.value_counts().sort_index(),coverage[coverage==0])


if __name__ == "__main__":
    experiment()
