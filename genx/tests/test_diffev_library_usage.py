"""
Regression test for DiffEv used as a library with parallel processing.

Covers two defects in ``genx/diffev.py``:

1. ``setup_parallel()`` reads ``custom_logging.mp_logger.queue``, but
   ``mp_logger`` is only created by ``custom_logging.setup_system()``, which is
   called from the CLI (``genx/run.py``) and the server (``genx/server.py``)
   only.  When GenX is used as a library it stays ``None`` and the resulting
   ``AttributeError`` is swallowed by ``optimize_thread`` into ``self.error``.

2. ``start_fit()`` / ``resume_fit()`` started the worker thread *before* setting
   ``self.running = True``, so a worker that finished or failed quickly had its
   ``running = False`` overwritten.  Together with (1) this makes the caller's
   ``while optimizer.is_running()`` loop spin forever.

Run from the project root (the directory holding both ``tests/`` and the
``genx`` package, i.e. ``genx/`` inside the source repository)::

    python -m unittest tests.test_diffev_library_usage -v
"""
import multiprocessing
import os
import time
import unittest

from genx import api
from genx.core import custom_logging

EXAMPLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "genx", "examples", "SuperAdam_SiO.hgx"
)


@unittest.skipUnless(os.path.exists(EXAMPLE), "example file not available")
class TestLibraryParallelFit(unittest.TestCase):
    def setUp(self):
        # Emulate a fresh library session. This matters for isolation: if an
        # earlier test in the same process happened to call setup_system(), the
        # bug would be masked and this test would pass on unfixed code.
        self._orig_mp_logger = custom_logging.mp_logger
        custom_logging.mp_logger = None
        # genx/diffev.py itself relies on 'spawn' for the parallel path.
        try:
            multiprocessing.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

    def tearDown(self):
        if self._orig_mp_logger is not None:
            custom_logging.mp_logger = self._orig_mp_logger

    def test_start_fit_completes_with_parallel_processing(self):
        if not os.path.exists(EXAMPLE):
            self.skipTest("example file not available")
        model, optimizer = api.load(EXAMPLE)
        opt = optimizer.opt
        opt.use_parallel_processing = True
        opt.parallel_processes = 2
        opt.parallel_chunksize = 1
        opt.use_max_generations = True
        opt.max_generations = 3

        started = optimizer.start_fit(model)
        self.assertTrue(started, "start_fit() refused to start the fit")

        timeout = 120.0
        deadline = time.time() + timeout
        while optimizer.is_running() and time.time() < deadline:
            time.sleep(0.2)

        self.assertFalse(
            optimizer.is_running(),
            "optimizer still reports running %0.0f s after start_fit(); "
            "the parallel fit never terminated" % timeout,
        )
        self.assertIsNone(optimizer.error, "optimizer reported an error: %r" % (optimizer.error,))


if __name__ == "__main__":
    unittest.main()
