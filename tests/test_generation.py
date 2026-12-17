import unittest
from unittest.mock import patch
import json
import collections
from turkish_rag.generation.generate import *
from turkish_rag.generation.audit import check


class GenerationChecks(unittest.TestCase):
    @unittest.skipUnless(TOP.exists(), "Run python -m turkish_rag to generate retrieval files")
    def test_every_input_against_passages(self):
        chunks={c["id"]:c["text"] for n in (128,256,512)
                for c in load_lines(RESULTS / f"chunks_{n}.jsonl")}
        template=PROMPT.read_text(encoding="utf8").strip()
        rows=inputs()
        counts=collections.Counter((r["method"],r["size"]) for r in rows)
        self.assertEqual(len(counts),9)
        self.assertEqual(set(counts.values()),{58})
        for r in rows:
            parts=[chunks[c] for c in r["chunks"]]
            self.assertEqual(len(parts),5)
            expected=template.split("\n\n")[0]+"\n\n"+"\n".join(f"[{j}] {text}" for j,text in enumerate(parts,1))
            expected+=f'\n\nSoru: {r["question"]}\nYanıt:'
            self.assertEqual(r["prompt"],FORMAT.format(user=expected))
            self.assertEqual(hash_text(r["prompt"]),r["prompt_sha256"])

    def test_reject_chat_marker_and_incomplete_input(self):
        for parts in (["ok"]*4,["ok"]*4+[""],["ok"]*4+["<|im_end|>"]):
            with self.assertRaises(ValueError):
                attach("{passage_5}","Test",parts)

    def test_reject_truncation_and_empty(self):
        with self.assertRaises(ValueError):
            infer("",[1]*CONTEXT)
        invalid=[
            dict(truncated=True,tokens_evaluated=2),
            dict(truncated=False,tokens_evaluated=1),
            dict(truncated=False,tokens_evaluated=2,stop_type="eos",content="  ")
        ]
        for r in invalid:
            with patch("turkish_rag.generation.generate.request",return_value=r),self.assertRaises(ValueError):
                infer("",[1,2])

    def test_templates_frozen(self):
        self.assertEqual(OPTIONS["n_predict"],128)
        self.assertEqual(OPTIONS["temperature"],0.0)
        self.assertEqual(sha(PROMPT),"a95c9bdd5addf68feabe7c5d59ec3c4cbd4483b8fd852b8dbf1a4ad9ee27f02b")
        self.assertEqual(OPTIONS["top_k"],1)

    @unittest.skipUnless((OUT/"checks.json").exists(),"Requires completed generation audit")
    def test_records_and_export(self):
        _,rows,_=check()
        self.assertEqual(len(rows),522)
        self.assertEqual(rows,load_lines(OUT/"answers.jsonl"))
        self.assertEqual(sha(OUT/"answers.jsonl"),json.loads((OUT/"checks.json").read_text())["sha256"])


if __name__=="__main__":
    unittest.main()
