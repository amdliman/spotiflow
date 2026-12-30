"""Installs the write guard in every interpreter that a test starts (this folder is first in its PYTHONPATH)."""

import os

import write_guard

if os.environ.get(write_guard.ROOTS):
    write_guard.install()
