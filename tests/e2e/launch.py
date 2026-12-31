"""Run ``app.main`` as Batch does, with the two things a test must change.

The stage config comes from ``E2E_CONFIG`` instead of the package, and the crawler may
reach loopback, where the test's blogs are; its guard refuses that address in production.
"""

import os
import sys
from pathlib import Path

import app.adapters.http as http
from app import main
from app.configs import Config

if __name__ == "__main__":
    refuse = http._is_blocked_ip
    http._is_blocked_ip = lambda ip: refuse(ip) and not ip.is_loopback
    config_path = Path(os.environ["E2E_CONFIG"])
    Config.path = staticmethod(lambda: config_path)  # type: ignore[method-assign]
    main.ROOT_DIR = Path(os.environ["E2E_ROOT"])
    sys.exit(main.cli())
