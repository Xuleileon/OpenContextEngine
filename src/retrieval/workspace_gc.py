"""Retire path-keyed local indexes after seven days of observed absence."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from shared_index import SharedVectorStore
from storage import fingerprint
from writer_lock import acquire_writer_lock


GRACE_SECONDS = 7 * 24 * 60 * 60
RECORD = 'workspace.json'


def _matches(state, root):
    return (root.is_absolute() and '..' not in root.parts
            and state.name == hashlib.sha256(str(root).encode()).hexdigest()[:24])


def _save(state, root, missing_since=None):
    temp = state/('workspace-' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('x', encoding='utf-8') as f:
            json.dump({'root': str(root), 'missingSince': missing_since}, f)
        temp.replace(state/RECORD)
    finally:
        temp.unlink(missing_ok=True)


def register_workspace(state, root):
    """Caller owns writer.lock. A successful open also cancels any old timer."""
    if not _matches(state, root) or not root.is_dir():
        return False
    _save(state, root)
    return True


def _missing(root):
    # Permission errors, broken symlinks and non-directories are not proof of removal.
    try:
        root.lstat()
    except FileNotFoundError:
        return True
    return False


def _clear_index(state):
    # Never recursively remove a workspace or a user-provided directory. Keep
    # writer.lock at the same inode so a concurrent opener cannot bypass it.
    for entry in state.iterdir():
        if entry.name in {'embeddings.sqlite', 'embeddings.sqlite-journal', 'embeddings.sqlite-wal',
                          'embeddings.sqlite-shm', 'worker.json', 'current.tmp'}:
            entry.unlink(missing_ok=True)
            continue
        if re.fullmatch(r'generation-[0-9a-f]{32}', entry.name):
            pattern = r'(metadata|files|units|unit-shards|vector-refs)\.json|vectors\.npy'
        elif entry.name in ('unit-shards', 'vector-shards'):
            pattern = r'[0-9a-f]{64}\.(json|npy|tmp)'
        else:
            continue
        if entry.resolve(strict=True) != entry or not entry.is_dir():
            continue
        for file in entry.iterdir():
            if re.fullmatch(pattern, file.name):
                file.unlink(missing_ok=True)
        if not any(entry.iterdir()):
            entry.rmdir()
    (state/RECORD).unlink()


def _inspect(state, shared, now):
    record = state/RECORD
    if state.is_symlink() or not record.is_file() or record.is_symlink() or state.resolve(strict=True) != state:
        return
    with acquire_writer_lock(state/'writer.lock'):
        data = json.loads(record.read_text(encoding='utf-8'))
        root = Path(data['root'])
        if not _matches(state, root):
            return
        since = data['missingSince']
        if not _missing(root):
            if since is not None:
                _save(state, root)
            return
        if type(since) is not int or not 0 < since <= now:
            _save(state, root, now)
            return
        if now - since < GRACE_SECONDS:
            return

        # Model changes can leave manifests in multiple pools. Acquire the same
        # nonblocking lock as BuildSlot before touching any published pointer.
        with ExitStack() as locks:
            stores = []
            for pool in shared.iterdir():
                if not re.fullmatch('[0-9a-f]{64}', pool.name) or pool.resolve(strict=True) != pool:
                    continue
                manifest = pool/'workspaces'/(fingerprint(str(state))+'.json')
                try:
                    manifest.stat()
                except FileNotFoundError:
                    continue
                locks.enter_context(acquire_writer_lock(pool/'writer-0.lock'))
                stores.append(SharedVectorStore(pool, dimensions=None, budget=None, workspace=state, stop=None))
            if not _missing(root):
                _save(state, root)
                return
            (state/'current.json').unlink(missing_ok=True)
            for store in stores:
                store.reclaim_retired()
            _clear_index(state)


def sweep(parent, shared, *, now=None):
    """Coalesce concurrent requests. Busy or inaccessible indexes retry on next use."""
    now = int(time.time()) if now is None else now
    try:
        with acquire_writer_lock(parent/'workspace-gc.lock'):
            for state in parent.iterdir():
                if re.fullmatch('[0-9a-f]{24}', state.name):
                    try:
                        _inspect(state, shared, now)
                    except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error):
                        continue
    except (OSError, ValueError):
        pass


class WorkspaceGC:
    def __init__(self, state, shared):
        self.parent, self.shared = state.parent, shared
        self.lock = threading.Lock()
        self.thread = None

    def schedule(self):
        # No timer, directory traversal or database work on the request thread.
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=sweep, args=(self.parent, self.shared),
                                               name='workspace-gc', daemon=True)
                self.thread.start()
