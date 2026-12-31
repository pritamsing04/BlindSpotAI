import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import baselines as b


def fixture():
    rng = np.random.default_rng(42)
    d = pd.DataFrame(rng.normal(size=(100,29)),columns=b.FEATURES)
    d.Amount = d.Amount.abs()
    d['Time'] = np.repeat([0,12,18,24],25)*3600
    d['Class'] = (d.V1>0).astype(int)
    return d


def quiet(day, configs=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return b.tune(day,configs)


class BaselineTests(unittest.TestCase):
    def test_fold_scaling(self):
        d = b.training(fixture()).copy()
        d.loc[d.Time>=12*3600,'V1'] += 10
        seen = []
        original = b.Logistic.fit
        def capture(model,*args,**kwargs):
            original(model,*args,**kwargs)
            seen.append(model.mean.copy())
        with patch.object(b.Logistic,'fit',capture):
            quiet(d,b.GRID['configs'][:1])
        self.assertEqual(len(seen),2)
        for mean,n in zip(seen,[25,50]):
            np.testing.assert_allclose(mean,d.iloc[:n][b.FEATURES].mean())

    def test_single_class_and_undefined(self):
        d = b.training(fixture()).copy()
        d['Class'] = 0
        m = quiet(d)
        self.assertTrue(m.constant_fallback.all())
        self.assertTrue(m.average_precision.isna().all())
        self.assertTrue(m.recall_at_k.isna().all())
        self.assertTrue((m.precision_at_k==0).all())
        _,w = b.choose_configs(m.iloc[::-1])
        self.assertEqual(w,dict(logistic='LR01',histogram='HG01',overall='LR01'))
        with self.assertRaises(ValueError):
            b.choose_configs(m.iloc[1:])

    def test_future_labels(self):
        d = fixture()
        one = quiet(b.training(d))
        d.loc[d.Time>=b.DAY,'Class'] ^= 1
        two = quiet(b.training(d))
        self.assertEqual(b.choose_configs(one)[1],b.choose_configs(two)[1])
        np.testing.assert_array_equal(one.hits,two.hits)
        with self.assertRaises(ValueError):
            b.tune(d)

    def test_average_precision_ties(self):
        self.assertEqual(b.ap(np.array([1,0,1,0]),np.ones(4)),.5)
        self.assertAlmostEqual(b.ap(np.array([1,0,1]),np.array([3,2,1])),5/6)
        self.assertEqual(b.rank(np.array([2.,3.,3.,2.]),3).tolist(),[1,2,0])

    def test_separable_and_frozen(self):
        x = np.zeros((100,29))
        x[:,0] = np.arange(100)
        y = (x[:,0]>=50).astype(int)
        for cid in ['LR02','HG01','R59','R30']:
            model = b.Scorer(cid)
            model.update(np.arange(100),x,y)
            s = model.score(x)
            self.assertGreater(s[80],s[20])
            model.update(np.arange(100),x,1-y)
            np.testing.assert_array_equal(model.score(x),s)
            if cid=='HG01':
                self.assertEqual(len(model.model.trees),32)
                self.assertTrue(all(len(t)<=13 for t in model.model.trees))

    def test_logistic_optimum(self):
        # The standardized predictor is +/-1. Check the penalized first-order condition.
        x = np.array([[-1.],[1.]])
        model = b.Logistic()
        model.fit(x,np.array([0,1]),1,False)
        intercept,coef = model.coef
        self.assertAlmostEqual(intercept,0)
        self.assertAlmostEqual(coef,2/(1+np.exp(coef)),places=4)

    def test_grid(self):
        configs = b.GRID['configs']
        self.assertEqual(len(set(c[0] for c in configs)),14)
        self.assertEqual(sum(c[1]=='logistic' for c in configs),6)
        self.assertEqual(sum(c[1]=='histogram' for c in configs),6)
        self.assertEqual(b.FEATURES,[f'V{i}' for i in range(1,29)]+['Amount'])
