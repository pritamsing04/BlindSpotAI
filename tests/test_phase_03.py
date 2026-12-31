import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import experiment
from replay import DAY, HOUR, FEATURES, Evaluator, Ridge, validate_selection


def fixture(times):
    d = pd.DataFrame(np.zeros((len(times),29)), columns=FEATURES)
    d['Time'] = times
    d['Class'] = np.arange(len(times)) % 2
    return d


class Trace(Ridge):
    def __init__(self):
        super().__init__('Risk')
        self.events = []

    def update(self, ids, x, y):
        self.events.append(('release',ids.tolist(),y.tolist()))
        super().update(ids,x,y)

    def select(self, ids, x, k):
        self.events.append(('select',ids.tolist(),x.shape))
        return super().select(ids,x,k)


class Isolation(unittest.TestCase):
    def test_edges_ties_and_empty_hours(self):
        ev = Evaluator(fixture([86399,86401,86400,86400,172792]))
        self.assertEqual(ev.train.tolist(), [0])
        trace = Trace()
        table, picks = ev.run(trace, 2)
        self.assertEqual(len(picks),24)
        self.assertEqual(picks[0].tolist(), [2,3])
        self.assertEqual(picks[-1].tolist(), [4])
        self.assertEqual(table.pool.tolist(),[3]+[0]*22+[1])
        self.assertEqual(table.released.tolist(),[0,2]+[0]*22)
        self.assertEqual(trace.events[1],('select',[2,3,1],(3,29)))
        self.assertEqual(trace.events[2],('release',[2,3],[0,1]))

    def test_release_before_selection(self):
        ev = Evaluator(fixture([0,DAY,DAY+HOUR,DAY+2*HOUR]))
        trace = Trace()
        table,_ = ev.run(trace,1,2)
        self.assertEqual(trace.events[3:5],[('release',[1],[1]),('select',[3],(1,29))])
        self.assertEqual(table.released.sum(),3)
        frozen = Trace()
        self.assertEqual(ev.run(frozen,1,24)[0].released.sum(),0)
        self.assertEqual(sum(e[0]=='release' for e in frozen.events),1)
        for d in [0,-1,1.5,True]:
            with self.assertRaises(ValueError):
                ev.run(Trace(),1,d)

    def test_invalid_picks(self):
        for raw in [[1,1],[-1,1],[0,1],[1,3],[1.0,2.0],[1],[[1,2]]]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_selection(np.array(raw),np.array([1,2]),2)

    def test_bad_window(self):
        for t in [-1,2*DAY,np.nan]:
            with self.assertRaises(ValueError):
                Evaluator(fixture([0,t]))

    def test_future_labels(self):
        d = fixture([0,1]+[DAY+h*HOUR for h in range(24) for _ in range(12)])
        d[FEATURES[:-1]] = np.random.default_rng(7).normal(size=(len(d),28))
        changed = d.copy()
        changed.loc[d.Time>=DAY+12*HOUR,'Class'] ^= 1
        for name in experiment.POLICIES:
            a = Evaluator(d).run(Ridge(name),10)[1]
            b = Evaluator(changed).run(Ridge(name),10)[1]
            self.assertEqual([v.tobytes() for v in a[:13]], [v.tobytes() for v in b[:13]])

    def test_unreviewed(self):
        d = fixture([0,DAY,DAY,DAY+HOUR,DAY+2*HOUR])
        a,b = Trace(),Trace()
        before, ids = Evaluator(d).run(a,1)
        self.assertEqual(ids[0].tolist(),[1])
        d.loc[2,'Class'] ^= 1
        after, other = Evaluator(d).run(b,1)
        self.assertNotEqual(before.frauds.sum(),after.frauds.sum())
        self.assertEqual(a.events,b.events)
        np.testing.assert_array_equal(a.rhs,b.rhs)
        self.assertEqual([i.tobytes() for i in ids],[i.tobytes() for i in other])

    def test_detached_buffers(self):
        ev = Evaluator(fixture([0,DAY,DAY+HOUR]))
        class Mutator:
            def update(self, ids,x,y):
                ids[:] = -1
                x[:] = 99
                y[:] = 99
            def select(self, ids,x,k):
                result = ids.copy()
                ids[:] = -1
                x[:] = 99
                return result
        ev.run(Mutator(),1)
        self.assertFalse(ev.x.any())
        self.assertEqual(ev.y.tolist(),[0,1,0])
        self.assertEqual(ev.windows[0][1].tolist(),[1])


def compare_local():
    """Optional real-input equivalence check. Never persist selections."""
    d = experiment.load(experiment.ROOT/'data/creditcard.csv', offline=True)
    ev = Evaluator(d)
    original = experiment.choose
    ordered = []
    def capture(*args):
        local = original(*args)
        ids = ev.windows[len(ordered)%24][1]
        ordered.append(ids[local].tobytes())
        return local
    with patch.object(experiment,'choose',capture):
        experiment.replay(d,[10,25,50],'Original')
    actual = [p.tobytes() for k in [10,25,50] for name in experiment.POLICIES
              for p in ev.run(Ridge(name),k)[1]]
    if actual != ordered or len(actual)!=216:
        raise ValueError('Ordered selections differ')
    print('216 ordered hourly selections matched')
