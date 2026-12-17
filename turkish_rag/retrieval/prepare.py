"""Audit the human split, chunk articles and encode only questions and passages."""
import json
import re
import unicodedata
from bisect import bisect_right, bisect_left
from pathlib import Path
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from .fetch import ROOT, fetch, digest, MODEL, DATA

SIZES = (128, 256, 512)
OVERLAP = 32
OUT = ROOT / "results"
CACHE = ROOT / "cache"


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def words(text):
    lowered = clean(text).translate(str.maketrans("Iİ", "ıi")).lower()
    return re.findall(r"[^\W_]+", lowered)


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def dump(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def audit():
    docs = load(ROOT / "data/corpus.jsonl")
    qs = load(ROOT / "data/queries.jsonl")
    labels = load(ROOT / "data/qrels/test.jsonl")
    gold = {r["query-id"]: r["corpus-id"] for r in labels if r["score"] == 1}
    sources = {d["_id"]: d["text"] for d in docs}
    assert len(docs) == len(sources) == 54
    assert len(qs) == len(gold) == len(labels) == len({q["_id"] for q in qs}) == 58
    assert len({clean(q["text"]) for q in qs}) == len(qs)
    fixed = []
    for q in qs:
        q["doc"] = gold[q["_id"]]
        raw = sources[q["doc"]]
        if q["answer_span"] not in raw:
            fixed.append(q["_id"])
        q["text"], q["answer_span"] = clean(q["text"]), clean(q["answer_span"])
        assert q["answer_span"] and q["text"]
        assert clean(raw).count(q["answer_span"]) == 1, q["_id"]
    for d in docs:
        d["text"] = clean(d["text"])
        assert d["text"] and d["url"]
    return docs, qs, dict(questions=len(qs), documents=len(docs), target_docs=len(set(gold.values())),
                          raw_chars=sum(map(len, sources.values())), normalized_matches=len(qs),
                          recovered=fixed, dataset=DATA, encoder=MODEL, overlap_target=OVERLAP)


def split_doc(doc, tok, size):
    """Pack whole words, counting E5 prefix and special tokens in each budget."""
    text = doc["text"]
    starts = [m.start() for m in re.finditer(r"\S+", text)]
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True,
                  verbose=False)["offset_mapping"]
    positions = [a for a, b in offsets]
    first = [bisect_left(positions, pos) for pos in starts] + [len(positions)]
    starts.append(len(text))
    budget = size - len(tok("passage:")["input_ids"])
    i = 0
    while i < len(starts) - 1:
        j = bisect_right(first, first[i] + budget) - 1
        while j > i:
            chunk = text[starts[i]:starts[j]].rstrip()
            length = len(tok("passage: " + chunk, verbose=False)["input_ids"])
            if length <= size:
                break
            j -= 1
        if j <= i:
            raise ValueError(f"Word exceeds budget in {doc['_id']}")
        yield dict(id=f"{size}-{doc['_id']}-{starts[i]}", doc=doc["_id"], text=chunk,
                   start=starts[i], end=starts[i] + len(chunk), tokens=length)
        if j == len(starts) - 1:
            break
        i = max(i + 1, bisect_left(first, first[j] - OVERLAP))


def prepare():
    fetch()
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(os.cpu_count() or 4, 6))
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    docs, qs, info = audit()
    model = SentenceTransformer(str(ROOT / "model"), device="cpu", local_files_only=True)
    tok = model.tokenizer
    assert tok.is_fast and model.max_seq_length >= max(SIZES)

    def encode(items, name):
        vectors = model.encode(items, batch_size=16, normalize_embeddings=True,
                               show_progress_bar=False, convert_to_numpy=True)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        np.save(CACHE / name, vectors)

    queries = ["query: " + q["text"] for q in qs]
    assert max(len(tok(q)["input_ids"]) for q in queries) <= model.max_seq_length
    encode(queries, "questions")
    info["sizes"] = {}
    for size in SIZES:
        chunks = [c for doc in docs for c in split_doc(doc, tok, size)]
        assert len(set(c["id"] for c in chunks)) == len(chunks)
        for doc in docs:
            group = [c for c in chunks if c["doc"] == doc["_id"]]
            assert group[0]["start"] == 0 and group[-1]["end"] == len(doc["text"])
            assert all(a["start"] < b["start"] <= a["end"]+1 for a,b in zip(group, group[1:]))
        path = OUT / f"chunks_{size}.jsonl"
        dump(path, chunks)
        lens = [c["tokens"] for c in chunks]
        info["sizes"][size] = dict(chunks=len(chunks), mean_tokens=round(float(np.mean(lens)), 2),
                                   max_tokens=max(lens), sha256=digest(path))
        print("Encoding", size, len(chunks), flush=True)
        encode(["passage: " + c["text"] for c in chunks], f"chunks_{size}")
    (OUT / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    prepare()
