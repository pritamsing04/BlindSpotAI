import unittest

import numpy as np
import pandas as pd

import adaptive as a
from replay import FEATURES


def fixture():
    d = pd.DataFrame(np.zeros((2+12*8,29)),columns=FEATURES)
    d['Time'] = np.r_[0,1,a.DAY+np.repeat(np.arange(8)*a.HOUR,12)]
    d['Class'] = 0
    d.loc[2:,'V1'] = np.tile(np.linspace(0,1,12),8)
    d.loc[13,'Class'] = 1
    ev = a.Evaluator(d)
    model = a.Ridge('Risk')
    model.mean,model.scale = np.zeros(29),np.ones(29)
    model.gram = np.eye(59)
    model.rhs[1],model.rhs[30] = 1.,-2.
    return ev,model


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.ev,self.model = fixture()
        self.rule = a.Rule(3,1,20)

    def play(self,mode='adaptive',delay=1):
        return a.simulate(self.ev,self.ev.windows,self.model,mode,self.rule,10,delay)

    def test_gate(self):
        rule = a.Rule(3,5,20)
        for hour,n,hits,expected in [(0,0,0,(1,'probe')),(1,0,0,(0,'sparse')),
                (2,4,4,(0,'sparse')),(2,5,1,(1,'yield_met')),
                (4,6,1,(0,'below_threshold')),(6,6,1,(1,'probe'))]:
            self.assertEqual(a.decision(rule,'adaptive',hour,10,n,hits),expected)
        self.assertEqual(a.decision(rule,'adaptive',0,9,0,0),(0,'no_capacity'))

    def test_delayed_exclusive_only(self):
        logs,_,_ = self.play('adaptive_frozen',2)
        self.assertEqual([d['released_count'] for d in logs[:3]],[0,0,1])
        self.assertIsNone(logs[1]['yield_rate'])
        self.assertEqual(logs[2]['yield_rate'],1)
        self.assertEqual(logs[2]['reason'],'yield_met')
        self.assertEqual(logs[2]['model_version'],0)
        self.assertEqual(logs[3]['reason'],'probe')

    def test_no_feedback(self):
        for mode in a.MODES:
            logs,picks,scores = self.play(mode,24)
            _,original,expected = self.play(mode,None)
            self.assertEqual(scores,expected)
            self.assertTrue(all(d['released_count']==d['model_version']==0 for d in logs))
            self.assertEqual([x.tobytes() for x in picks],[x.tobytes() for x in original])
        logs,_,_ = self.play(delay=24)
        self.assertEqual([d['hour'] for d in logs if d['reason']=='probe'],[0,3,6])

    def test_unreleased_and_unreviewed(self):
        logs,picks,_ = self.play(delay=3)
        unselected = list(set(self.ev.windows[0][1])-set(picks[0]))
        self.ev.y[unselected] ^= 1
        self.assertEqual(self.play(delay=3)[0],logs)
        self.ev.y[13] ^= 1
        new,after,_ = self.play(delay=3)
        self.assertEqual(new[:3],logs[:3])
        self.assertNotEqual(new[3]['released_hits'],logs[3]['released_hits'])
        self.assertEqual([i.tobytes() for i in picks[:3]],[i.tobytes() for i in after[:3]])

    def test_order_independence(self):
        def run(modes):
            result = {}
            for mode in modes:
                logs,picks,scores = self.play(mode)
                result[mode] = logs,[i.tobytes() for i in picks],scores
            return result
        self.assertEqual(run(a.MODES),run(reversed(a.MODES)))

    def test_fixed_control(self):
        logs,_,live = self.play('fixed')
        frozen,_,static = self.play('fixed_frozen')
        self.assertNotEqual(live,static)
        self.assertEqual([r['slots'] for r in logs],[r['slots'] for r in frozen])
        self.assertEqual(logs[8]['model_version'],8)
        self.assertEqual(frozen[8]['model_version'],0)

    def test_sparse_validation_and_day_two_rejection(self):
        d = pd.DataFrame(np.zeros((4,29)),columns=FEATURES)
        d['Time'] = [0,1,12*a.HOUR,18*a.HOUR]
        d['Class'] = [0,1,0,1]
        rule,folds,reason = a.calibrate(d)
        self.assertEqual(rule,a.FALLBACK)
        self.assertEqual(reason,'predeclared_sparse_fallback')
        self.assertEqual(len(folds),16)
        d.loc[3,'Time'] = a.DAY
        with self.assertRaises(ValueError):
            a.calibrate(d)
