from paths import *
import fcntl
from contextlib import contextmanager

@contextmanager
def exclusive(f):
    with f.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def busy(f):
    try:
        with exclusive(f):return False
    except BlockingIOError:return True

