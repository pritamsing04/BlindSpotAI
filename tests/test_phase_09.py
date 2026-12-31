import unittest
from decimal import Decimal as D

from economics import Exposure, calculate, compare, scenarios


class EconomicsTests(unittest.TestCase):
    def setUp(self):
        self.sample = Exposure(10,D('140'),D('100'))

    def test_hand_calculation(self):
        result = calculate(self.sample,2,.5)
        self.assertEqual(result['modeled_value'],30)
        self.assertEqual(result['missed_exposure'],40)
        self.assertEqual(result['break_even_recovery'],D('0.2'))
        self.assertEqual(calculate(self.sample,2,0)['modeled_value'],-20)

    def test_zero_reviews(self):
        result = calculate(Exposure(0,140,0),2,1)
        self.assertEqual(result['modeled_value'],0)
        self.assertEqual(result['missed_exposure'],140)
        self.assertIsNone(result['break_even_recovery'])

    def test_zero_fraud(self):
        result = calculate(Exposure(10,0,0),2,1)
        self.assertEqual(result['modeled_value'],-20)
        self.assertIsNone(result['break_even_recovery'])

    def test_break_even_limits(self):
        self.assertIsNone(calculate(self.sample,11,1)['break_even_recovery'])
        self.assertEqual(calculate(self.sample,10,1)['break_even_recovery'],1)
        self.assertEqual(calculate(self.sample,0,0)['break_even_recovery'],0)

    def test_cancellation(self):
        for cost in (0,2,100):
            other = Exposure(10,140,D('90.01'))
            self.assertEqual(compare(self.sample,other,cost,'.5')['difference'],D('4.995'))
            self.assertEqual(compare(other,self.sample,cost,0)['difference'],0)

    def test_invalid_amounts(self):
        for value in (None,'','NaN','Infinity',-1):
            with self.assertRaises(ValueError):
                calculate(Exposure(10,140,value),2,.5)
        for case in [Exposure(0,140,1),Exposure(1,1,2),Exposure(-1,140,0)]:
            with self.assertRaises(ValueError):
                calculate(case,0,0)

    def test_invalid_scenarios(self):
        for cost,rate in [(-1,0),(0,-1),(1,1.01),('NaN',.2),(0,'Infinity')]:
            with self.assertRaises(ValueError):
                calculate(self.sample,cost,rate)
        for other in [Exposure(10,140,0,'USD'),Exposure(9,140,0),Exposure(10,141,0)]:
            with self.assertRaises(ValueError):
                compare(self.sample,other,0,1)

    def test_unique_scenarios(self):
        rows = scenarios([0,0,1],[0,.5,1])
        self.assertEqual(len(set(r['scenario_id'] for r in rows)),6)
