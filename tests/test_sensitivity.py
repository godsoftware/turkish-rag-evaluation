import unittest
import numpy as np
import pandas as pd
from turkish_rag.retrieval.sensitivity import prefix, DEST, OUT


class SensitivityTests(unittest.TestCase):
    def test_whole_passage_cutoff(self):
        lengths = np.array([10, 20, 4, 5])
        self.assertEqual([prefix(lengths,b) for b in [9,10,15,30,34,100]], [0,1,1,2,3,4])

    def test_derived_outputs(self):
        x = pd.read_csv(DEST / "budget_queries.csv")
        self.assertEqual(len(x),1566)
        self.assertTrue((x.used<=x.cap).all())
        self.assertEqual(len(pd.read_csv(DEST/"budget_pairs.csv")),108)
        original = pd.read_csv(OUT / "per_question.csv")
        self.assertEqual(set(original.groupby("qid").hit5.sum().loc[lambda s:s==0].index),
                         {"q032","q035","q037","q054"})
        self.assertEqual(len(original[original.hit5==1]),331)
        for cap, counts in [(512,[39,32,24]),(1024,[45,41,36]),(2560,[49,46,46])]:
            part = x[(x.method=="E5") & (x.cap==cap)]
            self.assertEqual(part.groupby("size").hit.sum().tolist(),counts)
        self.assertTrue((x.hit==((x["first"]>0)&(x["first"]<=x.passages))).all())
