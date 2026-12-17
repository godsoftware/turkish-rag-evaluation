"""Run with python -m unittest -v after python -m turkish_rag."""
import unittest
import json
import numpy as np
import pandas as pd
from turkish_rag.retrieval.prepare import clean, words, load, audit, OUT, SIZES, CACHE
from turkish_rag.retrieval.evaluate import dense_scores, fuse, score, METHODS


class UnitChecks(unittest.TestCase):
    def test_turkish(self):
        self.assertEqual(words("IŞIK İLİ İstanbul'da, ŞEKER!"), ["ışık","ili","istanbul","da","şeker"])
        self.assertEqual(clean("I\u0307laç\t \n  örneği "), "İlaç örneği")

    def test_reciprocal_ranks(self):
        a = np.array([2., 1., 0.])
        self.assertTrue(np.allclose(fuse(a, a[::-1]), [1/61+1/63,2/62,1/61+1/63]))
        self.assertTrue(np.allclose(fuse(a*0, a*0), [2/62]*3))

    def test_full_mrr_and_overlap(self):
        order = np.arange(6)
        gold = np.array([0,0,0,0,0,1], dtype=bool)
        same = np.ones(6, dtype=bool)
        result = score(order, gold, same)
        self.assertEqual((result["hit5"], result["rr"],result["status"]), (0, 1/6,"wrong_passage"))
        gold[4] = True
        result = score(order, gold, same)
        self.assertEqual((result["hit5"],result["chunk_recall5"]), (1,0.5))
        self.assertEqual(score(order, ~same, same)["status"],"boundary")
        self.assertEqual(score(order, gold & (order>4), order>4)["status"],"wrong_article")

    def test_index(self):
        m = np.eye(3, dtype=np.float32)
        self.assertTrue(np.allclose(dense_scores(m, m[::-1].copy()), m[::-1]))


@unittest.skipUnless((OUT / "top5.jsonl").exists() or (CACHE / "questions.npy").exists(),
                     "Run python -m turkish_rag to generate retrieval files")
class SnapshotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs, qs, cls.info = audit()
        cls.docs = {d["_id"]:d for d in docs}
        cls.qs = {q["_id"]:q for q in qs}
        cls.chunks = {c["id"]:c for n in SIZES for c in load(OUT / f"chunks_{n}.jsonl")}
        cls.rows = pd.read_csv(OUT / "per_question.csv").set_index(["size","method","qid"])

    def test_corpus_and_budgets(self):
        self.assertEqual(self.info["recovered"], ["q031"])
        self.assertEqual(self.info["target_docs"], 27)
        for c in self.chunks.values():
            self.assertEqual(c["text"],self.docs[c["doc"]]["text"][c["start"]:c["end"]])
            self.assertLessEqual(c["tokens"], int(c["id"].split("-")[0]))
        for size in SIZES:
            array = np.load(CACHE / f"chunks_{size}.npy")
            self.assertEqual(array.shape, (sum(k.startswith(str(size)+"-") for k in self.chunks),384))

    def test_top5_against_raw_evidence(self):
        runs = load(OUT / "top5.jsonl")
        seen = set()
        for r in runs:
            key = r["size"], r["method"], r["qid"]
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual(set(r), {"size", "method", "qid", "question", "chunks"})
            self.assertEqual(len(set(r["chunks"])),5)
            self.assertEqual(len(r["chunks"]),5)
            self.assertTrue(all(i.startswith(str(r["size"])+"-") for i in r["chunks"]))
            q = self.qs[r["qid"]]
            self.assertEqual(r["question"],q["text"])
            cs = [self.chunks[i] for i in r["chunks"]]
            matches = [i for i,c in enumerate(cs,1) if c["doc"]==q["doc"] and q["answer_span"] in c["text"]]
            row = self.rows.loc[key]
            self.assertEqual(row.hit5, int(bool(matches)))
            self.assertEqual(row.article5, int(any(c["doc"]==q["doc"] for c in cs)))
            if matches:
                self.assertEqual(row["rank"], matches[0])
            self.assertAlmostEqual(row.rr, 1/row["rank"] if row["rank"] else 0)
        self.assertEqual(seen, {(s,m,q) for s in SIZES for m in METHODS for q in self.qs})

class PublishedResults(unittest.TestCase):
    def test_summary(self):
        rows = pd.read_csv(OUT / "per_question.csv").set_index(["size","method","qid"], verify_integrity=True)
        self.assertEqual(len(rows), 522)
        summary = pd.read_csv(OUT / "summary.csv")
        self.assertEqual(len(summary),9)
        self.assertEqual(len(pd.read_csv(OUT / "paired.csv")),36)
        for row in summary.itertuples():
            group = rows.xs((row.size,row.method),level=["size","method"])
            self.assertEqual(len(group), row.n)
            self.assertEqual(group.hit5.sum(), row.hits)
            self.assertEqual(row.n,58)
            self.assertEqual(row.hits + row.wrong_article + row.wrong_passage + row.boundary,58)
            self.assertAlmostEqual(group.hit5.mean(),row.recall5,places=5)
            self.assertAlmostEqual(group.rr.mean(),row.mrr,places=5)


if __name__ == "__main__":
    unittest.main()
