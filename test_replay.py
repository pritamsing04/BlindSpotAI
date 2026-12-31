import unittest
import numpy as np
import pandas as pd
from experiment import ROOT, choose, POLICIES, replay, DAY, HOUR


class ReplayTests(unittest.TestCase):
    def test_slots(self):
        for k in [10,25,50]:
            for policy in POLICIES:
                p = choose(np.arange(60),-np.arange(60),policy,k,np.random.default_rng(42))
                self.assertEqual(len(set(p)),k)
                self.assertTrue(set(range(60-k+k//10,60)) <= set(p))

    def test_bad_budget(self):
        with self.assertRaises(ValueError):
            choose(np.arange(2),np.arange(2),'Risk',3,None)

    def test_accounting(self):
        d = pd.read_csv(ROOT/'results/hourly.csv')
        self.assertEqual(len(d),648)
        self.assertTrue((d.reviews==d.budget).all())
        self.assertTrue((d.hits<=d.frauds).all())
        groups = d.groupby(['variant','budget','hour'])
        self.assertTrue((groups.policy.nunique()==3).all())
        self.assertTrue((groups.frauds.nunique()==1).all())
        self.assertTrue((d.hits-d.extra+d.lost==groups.hits.transform('first')).all())

    def test_future_labels(self):
        rng = np.random.default_rng(8)
        d = pd.DataFrame(rng.normal(size=(600,28)),columns=[f'V{i}' for i in range(1,29)])
        d['Time'] = np.repeat(np.arange(-1,24)*HOUR+DAY,24)
        d['Amount'] = 1
        d['Class'] = rng.integers(2,size=len(d))
        original = replay(d,[10],'test')
        d.loc[d.Time>=DAY+12*HOUR,'Class'] ^= 1
        changed = replay(d,[10],'test')
        pd.testing.assert_frame_equal(original.query('hour<12'),changed.query('hour<12'))
