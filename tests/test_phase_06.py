import contextlib
import io
import unittest
import numpy as np
import pandas as pd

import fixed_budget as fb
from replay import FEATURES, DAY, HOUR


class FixedBudget(unittest.TestCase):
    def test_invalid_cli(self):
        for flag,value in [('--k','-1'),('--k','1.5'),('--reserve-fraction','-0.1'),
                           ('--reserve-fraction','1.01'),('--reserve-fraction','NaN'),
                           ('--reserve-fraction','inf'),('--seed','-2')]:
            with self.subTest(value=value),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                fb.parse([flag,value])

    def test_floor(self):
        self.assertEqual(fb.slots(100,100,.29),(100,29))
        self.assertEqual(fb.slots(25,3,.5),(3,1))
        self.assertEqual(fb.slots(25,25,.1),(25,2))
        with self.assertRaises(ValueError):
            fb.slots(1.5,3,.1)

    def test_ties_and_endpoints(self):
        ids = np.arange(10,16)
        risk = np.zeros(6)
        for k,f,expected in [(3,0,[10,11,12]),(3,1,[15,14,13]),(0,1,[]),(12,.5,[10,11,12,15,14,13])]:
            np.testing.assert_array_equal(fb.allocate(ids,risk,k,f,'disagreement',alt=ids),expected)
        self.assertEqual(fb.allocate(ids[:0],risk[:0],5,1,'random').size,0)

    def test_duplicates_and_backfill(self):
        order = np.array([7,5,8,0,2])
        np.testing.assert_array_equal(fb.fill(order,4,2,[7,2,2,99]),[7,5,2,8])
        np.testing.assert_array_equal(fb.fill(order,4,4,[]),order[:4])

    def test_random(self):
        def draw(seed):
            return fb.allocate(np.arange(100),np.zeros(100),30,1,'random',np.random.default_rng(seed))
        self.assertEqual(len(set(draw(42))),30)
        np.testing.assert_array_equal(draw(42),draw(42))
        self.assertFalse(np.array_equal(draw(42),draw(43)))

    def test_replay(self):
        d = pd.DataFrame(np.zeros((12,29)),columns=FEATURES)
        d['Time'] = [0]*6+[DAY]*4+[DAY+2*HOUR]*2
        d['Class'] = [0,1]*6
        ev = fb.Evaluator(d)
        for f in (0,1):
            h = fb.compare(ev,'fixture',[0,3],fb.POLICIES,f,42)
            totals = fb.summarize(h)
            self.assertTrue((totals[totals.K==0].reviews==0).all())
            self.assertTrue((totals[totals.K==3].reviews==5).all())
            self.assertTrue((h[h.hour==1].available==0).all())
            if not f:
                self.assertFalse(h.net.any())
            self.assertIn('<polyline',fb.chart(h))
            h.loc[h.hour==23,'cumulative_net'] += 1
            with self.assertRaises(ValueError):
                fb.summarize(h)
