"""Concurrent chat requests share the POSIX slot files used by prompt_lite."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time

try:
    import fcntl
except ImportError:
    fcntl = None


class SharedKeySlots:
    def __init__(self, key, limit):
        self._digest = hashlib.sha256(key.encode()).hexdigest()
        self._limit = limit
        self._local = threading.BoundedSemaphore(limit)

    @contextmanager
    def acquire(self):
        with self._local:
            if fcntl is None:
                yield
                return

            folder = Path(tempfile.gettempdir()) / f"prompt-lite-keys-{os.getuid()}"
            folder.mkdir(mode=0o700, exist_ok=True)
            stat = folder.stat()
            if folder.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
                raise PermissionError(f"Expected a private worker directory: {folder}")
            while True:
                for number in range(self._limit):
                    name = self._digest if number == 0 else f"{self._digest}.{number}"
                    with (folder / name).open("a+b") as slot:
                        try:
                            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        yield
                        return
                time.sleep(0.05)
