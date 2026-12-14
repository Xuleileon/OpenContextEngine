from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/retrieval'))
from live import LiveIndex
from workspace_gc import GRACE_SECONDS, RECORD, register_workspace, sweep
from writer_lock import acquire_writer_lock


class WorkspaceGCTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.cache = self.base/'states'
        self.shared = self.base/'pools'
        self.source = self.base/'worktree 中文'
        self.source.mkdir()
        (self.source/'only.txt').write_text('only in this worktree')
        self.now = 1700000000

    def manager(self, root, **overrides):
        state = self.cache/hashlib.sha256(str(root).encode()).hexdigest()[:24]
        config = dict(root=str(root), state=str(state), managedWorkspace=True,
                      sharedIndexDirectory=str(self.shared), embeddingIdentity='test',
                      embeddingUrl='test', embeddingDimensions=2, reranker={}, **overrides)
        def embed(url, body, key, timeout):
            return {'data': [{'index': i, 'embedding': [1., 0.]} for i in range(len(body['input']))]}
        manager = LiveIndex(config, embed=embed, engine_factory=lambda units, vectors, *a, **kw: vectors)
        self.addCleanup(manager.close)
        return manager

    def build(self, root, **kwargs):
        m = self.manager(root, **kwargs)
        snap = m.scan()
        m.generation = m._build(snap, m.identity(snap))
        m.close()
        return m

    def scan(self, after=0):
        sweep(self.cache, self.shared, now=self.now + after)

    def test_grace_return_and_expiration_during_status_and_search(self):
        m = self.build(self.source)
        pointer, record = m.state/'current.json', m.state/RECORD
        moved = self.base/'moved'
        self.source.rename(moved)
        other = self.base/'other'
        other.mkdir()
        observer = self.manager(other)
        with patch('workspace_gc.time.time', return_value=self.now):
            observer.status()
            observer.workspace_gc.thread.join(5)
        self.assertEqual(json.loads(record.read_text())['missingSince'], self.now)
        self.scan(GRACE_SECONDS - 1)
        self.assertTrue(pointer.exists())
        moved.rename(self.source)
        self.scan(GRACE_SECONDS)
        self.assertIsNone(json.loads(record.read_text())['missingSince'])
        self.source.rename(moved)
        self.scan(GRACE_SECONDS + 1)
        self.assertTrue(pointer.exists())
        (m.state/'unrelated.txt').write_text('keep')
        with patch('workspace_gc.time.time', return_value=self.now + 2*GRACE_SECONDS + 1):
            observer.enter_query()
            observer.workspace_gc.thread.join(5)
            observer.leave_query()
        self.assertEqual({p.name for p in m.state.iterdir()}, {'writer.lock', 'unrelated.txt'})
        self.assertTrue((moved/'only.txt').exists())
        self.assertFalse(m.vector_store.manifest.exists())
        self.assertFalse(list(m.vector_store.directory.glob('*.npy')))
        self.assertIsNone(observer.generation)

    def test_live_writer_and_pool_lock_defer_expiration(self):
        m = self.build(self.source)
        self.source.rename(self.base/'elsewhere')
        self.scan()
        for lock in (m.state/'writer.lock', m.vector_store.state/'writer-0.lock'):
            with acquire_writer_lock(lock):
                self.scan(GRACE_SECONDS)
                self.assertTrue((m.state/'current.json').exists())
        self.scan(GRACE_SECONDS)
        self.assertFalse((m.state/'current.json').exists())

    def test_failed_reclamation_retries_and_preserves_pinned_builds(self):
        m = self.build(self.source)
        self.source.rename(self.base/'absent')
        self.scan()
        store = m.vector_store
        with patch('shared_index.SharedVectorStore.open', side_effect=OSError('interrupted')):
            self.scan(GRACE_SECONDS)
        self.assertTrue(store.manifest.exists())
        self.assertTrue((m.state/RECORD).exists())
        with store.build_pin() as pin:
            pin(m.generation.engine.references)
            self.scan(GRACE_SECONDS + 1)
            m.generation.engine.validate()
        self.assertFalse(store.manifest.exists())
        self.assertFalse((m.state/RECORD).exists())

    def test_original_root_must_match_hash_and_absence_must_be_confirmed(self):
        m = self.build(self.source)
        record = m.state/RECORD
        for raw in ['{', '{}', json.dumps({'root': str(self.base/'wrong'), 'missingSince': 1})]:
            record.write_text(raw)
            self.scan()
            self.assertTrue((m.state/'current.json').exists())
        record.unlink()
        self.scan()
        self.assertFalse(record.exists())
        # An old generation restored from disk becomes eligible on its next open.
        restored = self.manager(self.source)
        self.assertIsNotNone(restored._restore(m.generation.snapshot, m.generation.identity))
        restored.close()
        self.assertTrue(record.is_file())
        with patch('workspace_gc._missing', side_effect=PermissionError):
            self.scan()
        self.assertIsNone(json.loads(record.read_text())['missingSince'])
        self.assertFalse(register_workspace(m.state, self.base/'other'))

    def test_retirement_keeps_overlapping_workspace_and_collects_old_model_pool(self):
        child = self.source/'child'
        child.mkdir()
        (child/'shared.txt').write_text('shared by two directories')
        kept = self.build(child)
        original = self.build(self.source)
        newer = self.build(self.source, embeddingRevision='2')
        self.source.rename(self.base/'offline')
        self.scan()
        # The retained child's path returns at the deadline.
        child.mkdir(parents=True)
        (child/'shared.txt').write_text('shared by two directories')
        self.scan(GRACE_SECONDS)
        self.assertTrue((original.state/'current.json').exists())
        self.source.rename(self.base/'offline-again')
        self.scan(2*GRACE_SECONDS)
        with acquire_writer_lock(kept.state/'writer.lock'):
            self.scan(3*GRACE_SECONDS)
        self.assertFalse(original.vector_store.manifest.exists())
        self.assertFalse(newer.vector_store.manifest.exists())
        self.assertTrue(kept.vector_store.manifest.exists())
        kept.generation.engine.validate()
        self.assertFalse(list(newer.vector_store.directory.glob('*.npy')))
        with closing(kept.vector_store.open()) as db:
            self.assertEqual(db.execute('SELECT text FROM source_texts').fetchall(), [('shared by two directories',)])
            self.assertEqual(db.execute('SELECT count(*) FROM vector_locations').fetchone()[0], 1)

    def test_unregistered_and_corrupt_records_are_never_followed(self):
        m = self.build(self.source)
        self.source.rename(self.base/'absent')
        (m.state/RECORD).unlink()
        self.scan()
        self.scan(GRACE_SECONDS)
        self.assertTrue((m.state/'current.json').exists())
        if sys.platform == 'win32':
            return
        external = self.base/'elsewhere'
        m.state.rename(external)
        (external/RECORD).write_text(json.dumps({'root': str(self.source), 'missingSince': 1}))
        m.state.symlink_to(external, target_is_directory=True)
        self.scan()
        self.assertTrue((external/'current.json').exists())
