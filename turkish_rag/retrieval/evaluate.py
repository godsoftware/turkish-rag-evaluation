"""Rank all passages and compute paired, evidence-level retrieval diagnostics."""
from itertools import combinations
import json

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy.stats import rankdata
from .prepare import SIZES, OUT, CACHE, audit, words, dump, load, digest

K = 5
RRF_K = 60
METHODS = ("BM25", "E5", "RRF")


def fuse(a, b):
    # Midranks keep a large zero-score tail from voting in corpus order.
    return sum(1.0 / (RRF_K + rankdata(-s, method="average")) for s in (a, b))


def dense_scores(passages, queries):
    index = faiss.IndexFlatIP(passages.shape[1])
    index.add(np.ascontiguousarray(passages, dtype="float32"))
    scores, ids = index.search(queries, len(passages))
    aligned = np.empty_like(scores)
    np.put_along_axis(aligned, ids, scores, axis=1)
    assert np.allclose(aligned, queries @ passages.T, atol=2e-5)
    return aligned


def score(order, relevant, same_doc):
    ranked = relevant[order]
    positions = np.flatnonzero(ranked)
    first = int(positions[0]) + 1 if len(positions) else 0
    hit = int(0 < first <= K)
    article = int(same_doc[order[:K]].any())
    status = ("hit" if hit else "boundary" if not first else
              "wrong_passage" if article else "wrong_article")
    return dict(hit5=hit, article5=article, gold_chunks=len(positions),
                chunk_recall5=float(ranked[:K].sum() / max(len(positions), 1)),
                rank=first, rr=1.0/first if first else 0.0, status=status)


def paired_intervals(df):
    """Cluster bootstrap by gold article, preserving pairing and question weighting."""
    keys = ["size", "method"]
    matrix = df.pivot(index=["doc", "qid"], columns=keys, values="hit5")
    grouped = matrix.groupby(level="doc")
    counts = grouped.size().to_numpy()
    rng = np.random.default_rng(20261217)
    chosen = rng.integers(0, len(counts), size=(10000, len(counts)))
    samples = grouped.sum().to_numpy()[chosen].sum(axis=1) / counts[chosen].sum(axis=1)[:, None]
    rows = []
    for i, j in combinations(range(len(matrix.columns)), 2):
        a, b = matrix.columns[i], matrix.columns[j]
        diff = matrix[a] - matrix[b]
        low, high = np.quantile(samples[:, i] - samples[:, j], [0.025, 0.975])
        rows.append(dict(a=f"{a[1]}-{a[0]}", b=f"{b[1]}-{b[0]}", a_only=(diff>0).sum(),
                         b_only=(diff<0).sum(), delta=diff.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def evaluate():
    faiss.omp_set_num_threads(2)
    docs, qs, info = audit()
    meta = json.loads((OUT / "audit.json").read_text())
    assert all(meta[k] == v for k, v in info.items())
    qvecs = np.load(CACHE / "questions.npy")
    metrics, top = [], []
    for size in SIZES:
        path = OUT / f"chunks_{size}.jsonl"
        assert digest(path) == meta["sizes"][str(size)]["sha256"]
        chunks = load(path)
        dense = dense_scores(np.load(CACHE / f"chunks_{size}.npy"), qvecs)
        assert dense.shape == (len(qs), len(chunks))
        bm = BM25Okapi([words(c["text"]) for c in chunks], k1=1.5, b=0.75, epsilon=0.25)
        for q, d in zip(qs, dense):
            sparse = bm.get_scores(words(q["text"]))
            same_doc = np.array([c["doc"] == q["doc"] for c in chunks])
            relevant = same_doc & np.array([q["answer_span"] in c["text"] for c in chunks])
            for method, scores in zip(METHODS, [sparse, d, fuse(sparse, d)]):
                assert np.isfinite(scores).all()
                order = np.argsort(-scores, kind="stable")
                key = dict(size=size, method=method, qid=q["_id"])
                result = score(order, relevant, same_doc)
                metrics.append(dict(**key, doc=q["doc"], **result,
                                    context_tokens=sum(chunks[i]["tokens"] for i in order[:K])))
                # No gold labels, spans, article IDs or scores in the generator inputs.
                top.append(dict(**key, question=q["text"], chunks=[chunks[i]["id"] for i in order[:K]]))
    dump(OUT / "top5.jsonl", top)
    df = pd.DataFrame(metrics)
    assert len(df) == 522 and not df.duplicated(["size", "method", "qid"]).any()
    df.to_csv(OUT / "per_question.csv", index=False, float_format="%.10f")
    g = df.groupby(["size", "method"], sort=False)
    summary = g.agg(n=("qid","count"), hits=("hit5","sum"), recall5=("hit5","mean"),
                    mrr=("rr","mean"), article_hits=("article5","sum"),
                    chunk_recall5=("chunk_recall5","mean"), mean_input_tokens=("context_tokens","mean"))
    for error in ["boundary", "wrong_passage", "wrong_article"]:
        summary[error] = g.status.apply(lambda s: (s == error).sum())
    summary.to_csv(OUT / "summary.csv", float_format="%.6f")
    paired_intervals(df).to_csv(OUT / "paired.csv", index=False, float_format="%.6f")
    print(summary.to_string())


if __name__ == "__main__":
    evaluate()
