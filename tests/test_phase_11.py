import unittest
from pathlib import Path
import tempfile

import pandas as pd

import dashboard
import demo


class DashboardTests(unittest.TestCase):
    def panel(self):
        return dict(K=10,rows=[[100,3,10,1,2,1,0] for _ in range(24)],
                    total=dict(zip(demo.FIELDS,[2400,72,240,24,48,24,0])))

    def test_valid(self):
        self.assertEqual(demo.validate(self.panel())['K'],10)

    def test_missing_and_empty(self):
        for size in (0,23):
            obj=self.panel()
            obj['rows']=obj['rows'][:size]
            with self.assertRaises(ValueError):
                demo.validate(obj)

    def test_conflicting_evidence(self):
        for index in [1,2,3,4,5,6]:
            obj=self.panel()
            obj['rows'][0][index]=20
            with self.assertRaises(ValueError):
                demo.validate(obj)

    def test_totals(self):
        obj=self.panel()
        obj['total']['hits']+=1
        with self.assertRaises(ValueError):
            demo.validate(obj)

    def test_inline_escape_and_network(self):
        html=demo.render(dict(memo='</script><img src=x onerror=alert(1)>'))
        self.assertNotIn('<img src=x',html)
        self.assertIn("connect-src 'none'",html)
        self.assertNotIn('https://',html)
        self.assertNotIn('http://',html)
        self.assertIn("getElementById",html)

    def test_reference_renderer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'original.html'
            dashboard.render(pd.read_csv(demo.ROOT/'results/summary.csv'),
                             pd.read_csv(demo.ROOT/'results/hourly.csv'),out)
            self.assertEqual(out.read_bytes(),(demo.ROOT/'results/dashboard.html').read_bytes())
