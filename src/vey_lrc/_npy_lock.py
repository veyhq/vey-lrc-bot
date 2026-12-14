"""Shared lock serializing numpy ``.npy``/``.npz`` header parsing.

``np.lib.format.read_array`` (and ``np.load``) parses ``.npy`` headers via
``ast.literal_eval``, which is not safe to run concurrently on CPython 3.11:
interleaved calls corrupt the AST constructor's recursion-depth accounting
and raise ``SystemError: AST constructor recursion depth mismatch``.
All threaded readers (window pack, audio pack) must share this one lock so
their header parses mutually exclude each other.
"""

from __future__ import annotations

import threading

NPY_READ_LOCK = threading.Lock()

__all__ = ["NPY_READ_LOCK"]
