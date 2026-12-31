import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import release as r
from offline_tests import guard


class ReleaseTests(unittest.TestCase):
    def test_inventory(self):
        for name in ['.env','data/creditcard.csv','predictions.csv','../README.md','models/a.pkl']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                r.inspect(name,b'',{})

    def test_secrets_redacted(self):
        for value in [b'ghp_'+b'x'*35,b'/Users/'+b'example/a',b'token='+b'x'*20]:
            with self.assertRaises(ValueError) as result:
                r.inspect('README.md',value,{})
            self.assertNotIn(value.decode(),str(result.exception))

    def test_rows_and_tampering(self):
        data=b'Time,V1,Class\n0,2,1'
        with self.assertRaises(ValueError):
            r.inspect('a.csv',data,{'a.csv':r.sha(data)})
        with self.assertRaises(ValueError):
            r.inspect('a.csv',b'hits\n2',{'a.csv':r.sha(b'hits\n1')})

    def test_symlink_and_traversal(self):
        with tempfile.TemporaryDirectory() as d, patch.object(r,'ROOT',Path(d).resolve()):
            (r.ROOT/'alias').symlink_to(r.ROOT/'hidden')
            for name in ['alias','../hidden']:
                with self.assertRaises(ValueError):
                    r.read(name)

    def test_offline(self):
        for event in ['socket.connect','socket.getaddrinfo','open']:
            with self.assertRaises(PermissionError):
                guard(event,('data/creditcard.csv',))

    def test_fresh_only(self):
        with tempfile.TemporaryDirectory() as d:
            items={'index.html':b'example','RELEASE_NOTES.md':b'private'}
            args=(Path(d),'site','site.zip',items)
            r.package(*args)
            with ZipFile(Path(d)/'site.zip') as z:
                self.assertEqual(z.namelist(),list(items))
            with self.assertRaises(FileExistsError):
                r.package(*args)
