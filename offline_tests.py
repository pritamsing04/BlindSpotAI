"""Run unittest discovery with Python network and private input access denied."""
from pathlib import Path
import sys
import unittest


def guard(event, args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.bind'):
        raise PermissionError('Network disabled for offline verification')
    if event=='open' and isinstance(args[0],(str,bytes)):
        if Path(str(args[0])).name=='creditcard.csv':
            raise PermissionError('No private CSV access during verification')


if __name__=='__main__':
    sys.addaudithook(guard)
    suite=unittest.defaultTestLoader.discover('.')
    if suite.countTestCases()==0:
        raise RuntimeError('No tests discovered')
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
