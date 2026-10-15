"""Replace output files only after serialization has completed successfully."""
from contextlib import contextmanager
import os
import tempfile


@contextmanager
def atomic_output_path(path):
    destination = os.path.abspath(os.fspath(path))
    directory = os.path.dirname(destination)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".cmm-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        yield temporary
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
