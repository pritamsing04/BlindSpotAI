import unittest
from unittest.mock import patch
import pandas as pd

import memo as m


def fixture(h=2,b=1):
    row = dict(available=20,positives=3,reviews=5,hits=h,baseline_hits=b,
               added=max(h-b,0),displaced=max(b-h,0),net=h-b)
    return pd.DataFrame([dict(row,hour=i) for i in range(24)])


def example(h=2,b=1):
    primary = dict(m.aggregate(fixture(h,b),5),run_id='fixture',comparison_id='test',
                   policy='fixed',baseline='risk',variant='Original',delay=1,K=5,
                   source=dict(table='hourly.csv',key={'policy':'fixed'}))
    return dict(primary=primary,frozen_status='unavailable',frozen=None)


class MemoTests(unittest.TestCase):
    def test_directions(self):
        for h,b,phrase in [(2,1,'24 more'),(1,2,'24 fewer'),(1,1,'same number')]:
            p = example(h,b)
            self.assertIn(phrase,m.render(p,m.select_sentence(p['primary'])[0]))

    def test_bad_counts(self):
        for field,value in [('added',8),('displaced',-1),('net',0),('reviews',4),
                            ('positives',0),('hits',99),('baseline_hits',-10)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                m.aggregate(fixture().assign(**{field:value}),5)

    def test_missing_and_duplicate(self):
        data = fixture()
        for bad in (data.iloc[1:],pd.concat([data,data.iloc[:1]])):
            with self.assertRaises(ValueError):
                m.aggregate(bad,5)
        for key in (-1,0):
            with self.assertRaises(ValueError):
                m.one(pd.concat([data,data]),hour=key)

    def test_zero_denominators(self):
        p = example(0,0)
        p['primary'].update(m.aggregate(fixture(0,0).assign(available=0,positives=0,reviews=0),5))
        self.assertIn('Insufficient',m.render(p,m.select_sentence(p['primary'])[0]))

    def test_unavailable_timeout_and_invalid(self):
        r = example()['primary']
        expected = m.select_sentence(r)[0]
        for err in [ConnectionRefusedError(),TimeoutError(),ValueError('invalid JSON')]:
            with patch.object(m,'local_choice',side_effect=err):
                self.assertEqual(m.select_sentence(r,'local'),(expected,'fallback'))

    def test_invented_metrics_and_causes(self):
        r = example()['primary']
        approved = m.select_sentence(r)[0]
        for bad in [dict(approved,hits=999),dict(approved,cause='stolen card'),
                    dict(approved,sentence_id='loss_direct'),dict(approved,evidence_keys=['unknown']),
                    {},None,'invented finding']:
            with patch.object(m,'local_choice',return_value=bad):
                self.assertEqual(m.select_sentence(r,'local'),(approved,'fallback'))
        with self.assertRaises(ValueError):
            m.unique_json([('key',1),('key',2)])

    def test_approved_choice(self):
        p = example()
        with patch.object(m,'local_choice',side_effect=lambda name,options:options[1]):
            choice,status = m.select_sentence(p['primary'],'local')
        self.assertEqual(status,'local')
        self.assertIn('+24',m.render(p,choice))

    def test_mismatched_frozen(self):
        p = example()
        p.update(frozen_status='verified',frozen=dict(p['primary'],delay=24,K=10))
        with self.assertRaises(ValueError):
            m.render(p,m.select_sentence(p['primary'])[0])

    def test_conflicting_totals(self):
        df = fixture().assign(policy='fixed',result_id='sample',comparator='risk')
        row = dict(m.aggregate(df,5),comparison_id='sample',variant='Original',K=5,delay=1,
                   challenger='fixed',baseline='risk',challenger_id='sample',baseline_id='other')
        row['challenger_hits'] = row.pop('hits')+1
        with self.assertRaisesRegex(ValueError,'conflict'):
            m.evidence((df,pd.DataFrame([row]),None),'sample')
