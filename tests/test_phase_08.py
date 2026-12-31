import unittest
import numpy as np
import pandas as pd
import stability as s


def trace(policy):
    key = 'fixture-k10-d1'
    return pd.DataFrame(dict(run_id='fixture',match_id=key,result_id=key+'-'+policy,
        K=10,delay=1,variant='Original',policy=policy,hour=np.arange(24),
        available=50,positives=5,reviews=10,hits=3))


class StabilityTests(unittest.TestCase):
    def setUp(self):
        self.l = trace('fixed')
        self.r = trace('risk')

    def test_ties_and_reordering(self):
        row = s.sensitivity(s.paired_hours(self.l.iloc[::-1],self.r))
        self.assertEqual((row['ties'],row['net'],row['losses'],row['wins']),(24,0,0,0))

    def test_negative(self):
        self.l['hits'] = 2
        row = s.sensitivity(s.paired_hours(self.l,self.r))
        self.assertEqual((row['losses'],row['net'],row['omit_0']),(24,-24,-18))

    def test_influential_block(self):
        self.l.loc[[6,8,11],'hits'] = 4
        self.l.loc[12,'hits'] = 2
        row = s.sensitivity(s.paired_hours(self.l,self.r))
        self.assertEqual((row['net'],row['block_1'],row['omit_1']),(2,3,-1))
        self.assertEqual(row['omit_2'],3)

    def test_missing_and_duplicate_hours(self):
        for bad in (self.l.iloc[1:],pd.concat([self.l,self.l.iloc[:1]])):
            with self.assertRaises(ValueError):
                s.paired_hours(bad,self.r)

    def test_mismatched_ids_and_population(self):
        for field,value in [('run_id','bad'),('result_id','other'),('match_id','x'),
                            ('variant','Distinct'),('K',25),('delay',3),('reviews',9),
                            ('available',51),('positives',4)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                s.paired_hours(self.l.assign(**{field:value}),self.r)

    def test_seed_statistics(self):
        data = pd.DataFrame(dict(K=10,seed=range(30),hits=range(30)))
        row = s.spread(data).iloc[0]
        self.assertAlmostEqual(row.sample_sd,np.std(np.arange(30),ddof=1))
        self.assertAlmostEqual(row.p05,1.45)
        self.assertAlmostEqual(row.p95,27.55)
        self.assertEqual(row['median'],14.5)
        with self.assertRaises(ValueError):
            s.spread(data.assign(seed=0))
