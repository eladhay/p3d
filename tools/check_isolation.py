"""Require the real, unprivileged Linux sandbox regression to pass in CI."""

import os
import sys
import unittest

from p3d.config import Config
from p3d.tools import sandbox


def main() -> int:
    if sys.platform != "linux" or os.geteuid() == 0:
        sys.exit("Run this check as an unprivileged user on Linux.")
    probe = sandbox.probe(Config.load())
    if not probe["working"]:
        sys.exit("A working bubblewrap sandbox is required. " + probe["note"])
    from tests.test_native_tools import NativeToolTests

    test = NativeToolTests("test_real_sandbox_blocks_network_home_and_outside_writes")
    result = unittest.TextTestRunner(verbosity=2).run(test)
    if (not result.wasSuccessful() or result.testsRun != 1 or result.skipped
            or result.expectedFailures):
        sys.exit("Missing or failed sandbox regression.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
