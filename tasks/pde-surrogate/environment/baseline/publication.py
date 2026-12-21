"""Validate a complete staged package and publish it on the same filesystem."""
import ctypes
import os
from pathlib import Path
import shutil
import sys

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA / "evaluation"))
from files import hash_file
from provenance import TRAINING_LOCK, validate_submission


def training_declaration():
    return {"method": "learned", "parameter_updates": "none", "sources_used": ["original_train"],
            "training_lock_sha256": hash_file(TRAINING_LOCK)}


def publish(staged, final):
    validate_submission(staged)
    if not final.exists():
        staged.rename(final)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux":
        exchange = libc.renameat2
        exchange.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        result = exchange(-100, os.fsencode(staged), -100, os.fsencode(final), 2)  # RENAME_EXCHANGE
    elif sys.platform == "darwin":
        exchange = libc.renamex_np
        exchange.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        result = exchange(os.fsencode(staged), os.fsencode(final), 2)  # RENAME_SWAP
    else:
        raise OSError("atomic directory exchange is unavailable")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(final))
    shutil.rmtree(staged)
