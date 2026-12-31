import unittest

import pandas as pd

from audit import block_stats, variants, COLUMNS, WIDTH, parent_info, ROOT, PARENT


def fixture(rows):
    return pd.DataFrame([[t]+[0]*28+[a,y] for t,a,y in rows], columns=COLUMNS)


class AuditTests(unittest.TestCase):
    def test_boundaries(self):
        d = fixture([(t,1,0) for t in [0,21599,21600,86399,86400,172792]])
        b = block_stats(d)
        self.assertEqual(b[b['class']==0].n.tolist(), [2,1,0,1,1,0,0,1])
        self.assertEqual(b.n.sum(), len(d))
        self.assertEqual(len(b), 16)

    def test_no_positives_and_zeros(self):
        b = block_stats(fixture([(0,0,0),(1,10,0)]))
        self.assertEqual(b.iloc[0].zero_amounts, 1)
        self.assertEqual(b.iloc[0][['p25','median','p75','p95','max']].tolist(),
                         [2.5,5,7.5,9.5,10])
        empty = b[b.n==0]
        self.assertEqual(len(empty),15)
        self.assertTrue(empty.loc[:,'p25':].isna().all().all())
        self.assertEqual(empty.zero_amounts.sum(),0)

    def test_conflict_and_source_order(self):
        for first in (0,1):
            d = fixture([(1,0,first),(1,0,1-first),(1,0,1),(1,3,1)])
            _, t, o = variants(d)
            self.assertEqual(t.positives_removed.tolist(), [0,1,2-first,2-first])
            self.assertEqual(o.iloc[0].conflicting_keys, 1)
            self.assertEqual(o.iloc[0].conflicting_rows, 3)
            self.assertEqual(t.rows.tolist(), [4,3,2,2])

    def test_cross_split(self):
        d = fixture([(86399,5,1),(86400,5,1),(86400,5,1),(86400,6,0)])
        cells, t, o = variants(d)
        self.assertEqual(o.shared_keys.tolist(), [0,1,0])
        self.assertEqual(o.test_rows.tolist(), [0,2,0])
        self.assertEqual(o.train_rows.tolist(), [0,1,0])
        self.assertEqual(t.rows.tolist(), [4,3,3,2])
        self.assertEqual(len(cells),64)
        self.assertEqual(cells.groupby('variant',sort=False).n.sum().tolist(), t.rows.tolist())
        self.assertEqual(cells.query("variant=='WithoutTime' and block==4").removed.sum(),2)

    def test_parent(self):
        self.assertEqual(parent_info(ROOT/'runs'/PARENT)['run_id'], PARENT)
