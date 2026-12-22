"""Per-run logging that mirrors the results layout.

A campaign's console output is tee'd to a log file that sits under ``out/`` in
the same shape as the results under ``output/``:

    out/dms_results/<slug>__<hash>/<dataset>.log   <->   output/dms_results/.../<dataset>.csv

The tee flushes every line so console output and the log file update live.
"""

import os
import sys

DEFAULT_OUT_ROOT = "out"


def log_path(cfg, out_root=DEFAULT_OUT_ROOT, tag=""):
    """``out/dms_results/<slug>__<hash>/<dataset><tag>.log`` (dir created).

    ``tag`` (e.g. ``.sim3``) keeps per-simulation jobs from writing to one log.
    """
    d = os.path.join(out_root, "dms_results", cfg.dir_name())
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{cfg.dataset}{tag}.log")


class _Tee:
    """A stream that forwards writes to several streams, flushing each."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self):
        for st in self._streams:
            st.flush()

    def isatty(self):
        return bool(self._streams and getattr(self._streams[0], "isatty", lambda: False)())

    @property
    def encoding(self):
        return getattr(self._streams[0], "encoding", "utf-8") if self._streams else "utf-8"

    def fileno(self):
        return self._streams[0].fileno()


class tee_to_file:
    """Context manager: mirror stdout/stderr to ``path`` (line-flushed)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self._fh = open(self.path, "a", buffering=1)      # line-buffered
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _Tee(self._stdout, self._fh)
        sys.stderr = _Tee(self._stderr, self._fh)
        return self

    def __exit__(self, *exc):
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._fh.close()
        return False
