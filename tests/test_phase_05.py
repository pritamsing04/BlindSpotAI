import unittest
from unittest.mock import patch

import numpy as np

from blindspots import Challenger, IsolationForest, bands, nominate, paired
from experiment import choose


class BlindSpots(unittest.TestCase):
    def test_disjoint_all_positive(self):
        r = paired(range(5),[0,1],[2,3])
        self.assertEqual([r[k] for k in ('shared','added','displaced','missed_both')],[0,2,2,1])
        self.assertEqual(r['net'],0)

    def test_no_positive(self):
        self.assertFalse(any(paired([], [0,1], [1,2]).values()))

    def test_complete_overlap(self):
        r = paired([2,3],[1,2],[2,1])
        self.assertEqual((r['shared'],r['missed_both'],r['baseline_misses']),(1,1,1))
        self.assertEqual(r['added']+r['displaced'],0)

    def test_net_and_empty(self):
        self.assertEqual(paired([1],[0],[1])['net'],1)
        self.assertEqual(paired([1],[1],[0])['net'],-1)
        self.assertEqual(paired([1],[],[])['missed_both'],1)
        ids = np.arange(10)
        self.assertEqual(nominate(ids,ids,ids,0).size,0)
        self.assertEqual(nominate(ids,ids,ids,20).size,10)
        with self.assertRaises(ValueError):
            paired([1],[1,1],[2,3])
        with self.assertRaises(ValueError):
            paired([1],[1],[])

    def test_ties_and_reference_order(self):
        ids = np.arange(45)+300
        zeros = np.zeros(45)
        np.testing.assert_array_equal(nominate(ids,zeros,zeros,25),ids[:25])
        risk = np.arange(45)%7
        alt = np.arange(45)%5
        expected = choose(risk,alt,'Disagreement',25,None)
        np.testing.assert_array_equal(nominate(ids,risk,alt,25),ids[expected])
        np.testing.assert_array_equal(nominate(ids,zeros,ids,25),np.r_[ids[:23],344,343])

    def test_forest_direction_and_repeatability(self):
        x = np.r_[np.zeros(63),100.][:,None]
        scores = []
        for _ in range(2):
            forest = IsolationForest(trees=8,sample=64)
            forest.fit(x)
            scores.append(-forest.score_samples(x))
        np.testing.assert_array_equal(*scores)
        self.assertGreater(scores[0][-1],scores[0][0])
        forest.fit(x[:63])
        np.testing.assert_allclose(-forest.score_samples(x),.5)

    def test_training_filter_and_direction(self):
        p = Challenger('IF42')
        x = np.arange(20*29,dtype=float).reshape(20,29)
        y = np.arange(20)%2
        with patch.object(p.alt,'fit') as fit, patch.object(p.risk,'update'):
            p.update(np.arange(20),x,y)
            np.testing.assert_array_equal(fit.call_args.args[0],x[::2])
        with patch.object(p.risk,'score',return_value=np.zeros(20)), \
                patch.object(p.alt,'score_samples',return_value=-np.arange(20)):
            self.assertEqual(p.select(np.arange(20),x,10)[-1],19)

    def test_band_edges(self):
        result = list(bands(np.array([0.,1.,2.]),[1.,2.,3.],np.array([0,1,1]),
                            np.array([False,True,False])))
        self.assertEqual([r['rows'] for r in result],[1,1,1,0])
        self.assertEqual([r['baseline_misses'] for r in result],[0,0,1,0])
        self.assertTrue(all(r['small_group'] for r in result))


def verify_run(run_id):
    """Optional offline verification of all hourly partitions by Boolean masks."""
    import json
    import pandas as pd
    import blindspots as bs
    folder = bs.ROOT/'runs'/run_id
    manifest = json.loads((folder/'manifest.json').read_text())
    for name, checksum in manifest['outputs'].items():
        bs.require(bs.digest(folder/name)==checksum, name)
    d,_ = bs.acquire(bs.ROOT/'data/creditcard.csv',True)
    e = bs.Evaluator(d)
    pairs = pd.read_csv(folder/'paired_counts.csv')
    bs.require(len(pairs)==48 and pairs.run_id.eq(run_id).all(), 'Pair schema')
    base = e.run(bs.b.Scorer(bs.BASE),bs.K,24)[1]
    changes = []
    for name in ['R30','IF42']:
        c = e.run(Challenger(name),bs.K,24)[1]
        added, lost = set(),set()
        for h,ids in e.windows:
            row = pairs[(pairs.hour==h)&(pairs.challenger==name)].iloc[0]
            a,z = np.isin(ids,base[h]),np.isin(ids,c[h])
            masks = (a&z,z&~a,a&~z,~a&~z)
            counts = [e.y[ids[mask]].sum() for mask in masks]
            bs.require(counts==[row.shared,row.added,row.displaced,row.missed_both], 'Partition')
            added.update(ids[masks[1] & (e.y[ids]==1)])
            lost.update(ids[masks[2] & (e.y[ids]==1)])
        changes.append((added,lost))
    print('Common additions and displacements:',*[len(x&y) for x,y in zip(*changes)])
