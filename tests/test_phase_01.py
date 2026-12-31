import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import experiment
import provenance as p


class Ingestion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'sample.csv'
        self.frame = pd.DataFrame([[0]*31, [1]*31], columns=p.COLUMNS)
        self.raw = self.frame.to_csv(index=False).encode()
        for mock in (patch.object(p, 'SHA', hashlib.sha256(self.raw).hexdigest()),
                     patch.object(p, 'EXPECTED', dict(rows=2, positives=1, train_rows=2,
                         train_positives=1, test_rows=0, test_positives=0)),
                     patch('provenance.time.sleep')):
            mock.start()
            self.addCleanup(mock.stop)

    def test_schema(self):
        for bad in (self.frame.drop(columns='Class'), self.frame.rename(columns={'V1':'x'})):
            with self.assertRaisesRegex(ValueError, 'Expected Time'):
                p.validate(bad)

    def test_values(self):
        for col, val in [('V2', float('nan')), ('Amount', -1), ('Class', 2),
                         ('V3', float('inf')), ('V1','bad'), ('Time', -1)]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                p.validate(self.frame.assign(**{col:val}))

    def test_no_sorting(self):
        with self.assertRaisesRegex(ValueError, 'Time'):
            p.validate(self.frame.iloc[::-1])

    def test_counts(self):
        with self.assertRaisesRegex(ValueError, 'counts'):
            p.validate(self.frame.iloc[:1])

    @patch('provenance.urllib.request.urlopen')
    def test_cache(self, fetch):
        fetch.return_value = io.BytesIO(self.raw)
        _, info = p.acquire(self.path, False)
        self.assertTrue(info['retrieved_utc'])
        self.assertEqual(info['bytes'], len(self.raw))
        stamp = self.path.stat().st_mtime_ns
        for offline in (True, False):
            frame, info = p.acquire(self.path, offline)
            pd.testing.assert_frame_equal(frame, self.frame)
            self.assertIsNone(info['retrieved_utc'])
            self.assertEqual(stamp, self.path.stat().st_mtime_ns)
            self.assertEqual(self.path.read_bytes(), self.raw)
        fetch.assert_called_once_with(p.SOURCE, timeout=30)

    @patch('provenance.urllib.request.urlopen')
    def test_interrupted(self, fetch):
        class Broken(io.BytesIO):
            def read(self, size):
                if self.tell():
                    raise TimeoutError()
                return super().read(10)
        fetch.side_effect = lambda *a, **kw: Broken(self.raw)
        with self.assertRaises(TimeoutError):
            p.acquire(self.path, False)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    @patch('provenance.urllib.request.urlopen')
    def test_truncated(self, fetch):
        fetch.return_value = io.BytesIO(self.raw[:-3])
        with self.assertRaisesRegex(ValueError, 'SHA'):
            p.acquire(self.path, False)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    @patch('provenance.urllib.request.urlopen')
    def test_missing_offline(self, fetch):
        with self.assertRaises(FileNotFoundError):
            p.acquire(self.path, True)
        fetch.assert_not_called()

    @patch('provenance.urllib.request.urlopen')
    def test_invalid_before_fit(self, fetch):
        self.path.write_bytes(b'bad')
        with patch('sys.argv', ['experiment.py','--csv',str(self.path)]), \
                patch('experiment.features') as fit, self.assertRaisesRegex(ValueError,'SHA'):
            experiment.main()
        fit.assert_not_called()
        fetch.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b'bad')
