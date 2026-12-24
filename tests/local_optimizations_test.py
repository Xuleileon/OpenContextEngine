"""Regressions for Chinese BM25 terms, HTTP keep-alive/retry, concurrent search, and query cache."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'retrieval'))

from engine import Engine, terms, post, _HTTP_POOL, _HTTP_POOL_LOCK
from planning import plan_query


class ChineseTermsAndPlanningTests(unittest.TestCase):
    def test_terms_keeps_english_and_indexes_chinese_bigrams(self):
        self.assertEqual(terms('getUser_id std2'), ['get', 'user', 'id', 'std2'])
        cn = terms('暂时没处理成功')
        self.assertEqual(cn, ['暂时', '时没', '没处', '处理', '理成', '成功'])
        mixed = terms('检查项 std 挪到另一项')
        self.assertIn('std', mixed)
        self.assertIn('检查', mixed)
        self.assertIn('挪到', mixed)
        self.assertIn('一项', mixed)
        self.assertEqual(terms('空'), ['空'])

    def test_lexical_search_matches_chinese_ui_text(self):
        units = [
            {'id': 0, 'path': 'a.ts', 'name': 'ok', 'language': 'typescript', 'start': 1, 'edges': [],
             'text': 'return "保存完成";'},
            {'id': 1, 'path': 'b.ts', 'name': 'fail', 'language': 'typescript', 'start': 1, 'edges': [],
             'text': 'throw new Error("暂时没处理成功");'},
            {'id': 2, 'path': 'c.ts', 'name': 'move', 'language': 'typescript', 'start': 1, 'edges': [],
             'text': 'const label = "挪到另一项";'},
        ]
        engine = Engine(units, np.zeros((3, 4), dtype=np.float32), 'http://embed', {})
        scores = engine.lexical('暂时没处理成功')
        self.assertGreater(scores[1], 0)
        self.assertEqual(scores[0], 0)
        self.assertEqual(scores[2], 0)
        move_scores = engine.lexical('怎么挪到另一项')
        self.assertGreater(move_scores[2], 0)
        self.assertEqual(move_scores[1], 0)

    def test_plan_query_extracts_chinese_terms(self):
        plan = plan_query('检查项的标准 std 从哪里来，以及如何挪到另一项？')
        joined = [t for f in plan['facets'] for t in f['terms']]
        self.assertIn('std', joined)
        self.assertTrue(any('挪到另一项' in t for t in joined))


class HttpPoolAndRetryTests(unittest.TestCase):
    def setUp(self):
        with _HTTP_POOL_LOCK:
            for bucket in _HTTP_POOL.values():
                for _, conn in bucket:
                    conn.close()
            _HTTP_POOL.clear()

    def tearDown(self):
        with _HTTP_POOL_LOCK:
            for bucket in _HTTP_POOL.values():
                for _, conn in bucket:
                    conn.close()
            _HTTP_POOL.clear()

    def test_keep_alive_reuses_socket_and_retries_429_and_503(self):
        state = {'calls': 0, 'ports': [], 'close_next': False}
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get('Content-Length', '0'))
                _ = self.rfile.read(length)
                with lock:
                    state['calls'] += 1
                    n = state['calls']
                    state['ports'].append(self.client_address[1])
                    close_now = state['close_next']
                    state['close_next'] = False
                if n == 3:
                    body = b'{"error":"rate limited"}'
                    self.send_response(429)
                    self.send_header('Retry-After', '0.2')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if n == 4:
                    body = b'{"error":"unavailable"}'
                    self.send_response(503)
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({'ok': True, 'call': n}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                if close_now:
                    self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/v1/embeddings'
            r1 = post(url, {'input': ['a']}, 'k', timeout=5)
            r2 = post(url, {'input': ['b']}, 'k', timeout=5)
            self.assertEqual((r1['call'], r2['call']), (1, 2))
            self.assertEqual(state['ports'][0], state['ports'][1], 'Expected keep-alive socket reuse')
            r3 = post(url, {'input': ['c']}, 'k', timeout=5)
            self.assertEqual(r3['call'], 5)
            self.assertEqual(state['calls'], 5)
        finally:
            server.shutdown()
            server.server_close()

    def test_non_retryable_400_fails_immediately(self):
        calls = {'n': 0}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                calls['n'] += 1
                self.send_response(400)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'{}')

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaises(HTTPError) as ctx:
                post(f'http://127.0.0.1:{server.server_port}/v1/embeddings', {'x': 1}, 'k', timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            self.assertEqual(calls['n'], 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_stale_pooled_socket_reconnects_transparently(self):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/v1/embeddings'
            self.assertEqual(post(url, {'x': 1}, 'k', timeout=5), {'ok': True})
            # Simulate remote server dropping the idle pooled socket.
            with _HTTP_POOL_LOCK:
                for bucket in _HTTP_POOL.values():
                    for _, conn in bucket:
                        conn.sock.close()
            self.assertEqual(post(url, {'x': 2}, 'k', timeout=5), {'ok': True})
        finally:
            server.shutdown()
            server.server_close()


class ServerConcurrencyAndCacheTests(unittest.TestCase):
    def test_concurrent_cold_start_searches_and_query_cache(self):
        import importlib.util
        import tempfile
        import urllib.request
        from types import SimpleNamespace

        spec = importlib.util.spec_from_file_location('retrieval_server_opt', ROOT / 'scripts' / 'retrieval-server.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        barrier = threading.Barrier(4)
        ready_event = threading.Event()
        search_calls = {'n': 0}
        call_lock = threading.Lock()
        current_id = {'id': 'gen-1'}

        class FakeEngine:
            def search(self, plan, budget=8000, path_prefix=None):
                with call_lock:
                    search_calls['n'] += 1
                barrier.wait(timeout=5)
                return f"hit:{plan['intent']}", {'tokens': 12, 'elapsedMs': 5}

        class FakeLive:
            building = False

            def start(self):
                return self

            def enter_query(self):
                pass

            def leave_query(self):
                pass

            def current(self, timeout=30):
                if not ready_event.wait(timeout):
                    raise RuntimeError('index not ready')
                return SimpleNamespace(
                    identity=current_id['id'],
                    engine=FakeEngine(),
                    info={'completedAt': 1.0, 'degradedFiles': 0},
                )

            def verify(self, generation):
                if generation.identity != current_id['id']:
                    raise mod.IndexUnavailable('changed')

            def status(self):
                return {'status': 'ready'}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            port_holder = {}
            original_print = print

            def capture_print(*args, **kwargs):
                if args:
                    try:
                        data = json.loads(args[0])
                        if 'listening' in data:
                            port_holder['url'] = data['listening']
                            return
                    except Exception:
                        pass
                original_print(*args, **kwargs)

            cfg = {
                'root': tmp,
                'state': tmp,
                'serviceKey': 'secret-key',
                'port': 0,
                'reranker': {'baseUrl': 'http://127.0.0.1:1/v1'},
                'queryConcurrency': 4,
                'queueWaitSeconds': 10,
                'queryCacheSize': 8,
            }
            with patch.object(mod, 'LiveIndex', return_value=FakeLive()), patch('builtins.print', side_effect=capture_print):
                server_thread = threading.Thread(target=mod.serve, args=(cfg,), daemon=True)
                server_thread.start()
                deadline = time.monotonic() + 5
                while 'url' not in port_holder and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertIn('url', port_holder)

                def do_search(query):
                    req = urllib.request.Request(
                        port_holder['url'] + '/search',
                        data=json.dumps({'query': query, 'budget': 1000, 'freshnessWaitMs': 5000}).encode(),
                        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer secret-key'},
                        method='POST',
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return resp.status, json.loads(resp.read())

                results = []
                def worker(q):
                    results.append(do_search(q))

                threads = [threading.Thread(target=worker, args=(f'q{i}',)) for i in range(4)]
                for t in threads:
                    t.start()
                # Release index build after all 4 requests are waiting in parallel.
                time.sleep(0.15)
                ready_event.set()
                for t in threads:
                    t.join(timeout=10)

                self.assertEqual(len(results), 4)
                for status, body in results:
                    self.assertEqual(status, 200)
                    self.assertFalse(body['queryCache'])
                self.assertEqual(search_calls['n'], 4)

                # Repeating a query under the same generation hits the LRU cache.
                status, cached = do_search('q0')
                self.assertEqual(status, 200)
                self.assertTrue(cached['queryCache'])
                self.assertEqual(cached['context'], 'hit:q0')
                self.assertEqual(search_calls['n'], 4)

                # Changing generation identity invalidates the cache.
                current_id['id'] = 'gen-2'
                barrier = threading.Barrier(1)
                status, fresh = do_search('q0')
                self.assertEqual(status, 200)
                self.assertFalse(fresh['queryCache'])
                self.assertEqual(search_calls['n'], 5)

    def test_v2_literal_boost_path_prefix_dense_cache_and_updating_fallback(self):
        import tempfile
        from contextlib import closing
        from evidence import EvidenceEngine
        from storage import VectorStore
        from live import LiveIndex

        # 1. Exact literal/path/identifier boost + path_prefix filtering
        units = [
            {'id': 0, 'path': 'server/api/checks.ts', 'name': 'fetchSyCheckRow', 'symbol': 'server/api/checks.ts::fetchSyCheckRow',
             'language': 'typescript', 'kind': 'function', 'start': 1, 'end': 3, 'owner': None, 'edges': [], 'relations': [],
             'text': 'export function fetchSyCheckRow() {\n  return "/api/sy/checks";\n}'},
            {'id': 1, 'path': 'client/pages/Checks.tsx', 'name': 'ChecksPage', 'symbol': 'client/pages/Checks.tsx::ChecksPage',
             'language': 'typescript', 'kind': 'function', 'start': 1, 'end': 3, 'owner': None, 'edges': [], 'relations': [],
             'text': 'export function ChecksPage() {\n  return "暂时没处理成功";\n}'},
        ]
        eng = EvidenceEngine(units, np.ones((2, 4), dtype=np.float32), 'http://embed',
                             {'baseUrl': 'http://rank', 'model': 't', 'apiKey': 'k', 'api': 'rerank-batch'})
        lit_scores = eng.lexical('为什么会弹出"暂时没处理成功"')
        self.assertGreater(lit_scores[1], lit_scores[0] + 5.0)
        route_scores = eng.lexical('接口 /api/sy/checks 的 SyCheckRow 逻辑')
        self.assertGreater(route_scores[0], route_scores[1] + 5.0)

        def fake_model(url, body, *args):
            if 'input' in body:
                return {'data': [{'index': i, 'embedding': [1., 0., 0., 0.]} for i in range(len(body['input']))]}
            return {'results': [{'index': i, 'query_index': q, 'document_index': d, 'relevance_score': 0.9}
                                for i, (q, d) in enumerate(body['pairs'])]}

        with patch('evidence.post', side_effect=fake_model):
            ctx_server, _ = eng.search({'intent': 'find checks', 'facets': [{'question': 'find checks', 'terms': []}]},
                                       budget=1000, path_prefix='server/')
            self.assertIn('Path: server/api/checks.ts', ctx_server)
            self.assertNotIn('client/pages/Checks.tsx', ctx_server)
            with self.assertRaises(ValueError):
                eng.search({'intent': 'find', 'facets': []}, path_prefix='../outside')

        # 2. VectorMatrix in-memory dense cache produces identical results without reloading shards
        with tempfile.TemporaryDirectory() as tmp:
            store = VectorStore(Path(tmp), 4, 1024 * 1024)
            with closing(store.open()) as db:
                refs = store.put(db, ['a', 'b'], np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32))
            mat = store.matrix([refs['a'], refs['b']], max_resident_bytes=1024 * 1024)
            q = np.array([[1], [0], [1], [0]], dtype=np.float32)
            first = mat @ q
            with patch('storage.np.load', side_effect=AssertionError('Should use cached dense matrix')):
                second = mat @ q
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(first, [[4], [12]])

        # 3. LiveIndex snapshot TTL reuse (non-strict freshness mode)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / 'repo'
            repo.mkdir()
            (repo / 'server').mkdir()
            (repo / 'server' / 'handler.ts').write_text('export function handle() {\n  return "暂时没处理成功";\n}\n', encoding='utf-8')
            mgr = LiveIndex({
                'root': str(repo), 'state': str(base / 'state'),
                'embeddingIdentity': 'https://model.example/v1', 'embeddingUrl': 'http://test/v1',
                'embeddingKey': 'k', 'reranker': {}, 'strictFreshness': False, 'snapshotCacheSeconds': 5.0,
            })
            try:
                snap = mgr.scan(fresh=True)
                self.assertEqual(len(snap['files']), 1)
                with patch('live.discover_snapshot', side_effect=AssertionError('Snapshot TTL should reuse scan')):
                    _ = mgr.scan(fresh=True)
            finally:
                mgr.close()

        # 4. Worktrees are excluded; .agents/skills docs stay searchable for doc queries
        #    but do not crowd out real implementation code on implementation queries.
        from languages.files import path_exclusion
        self.assertEqual(path_exclusion('.claude/worktrees/agent-1/server/a.ts'), 'dependency-or-build-directory')
        self.assertIsNone(path_exclusion('.agents/skills/authz-guide/SKILL.md'))
        mixed_units = [
            {'id': i, 'path': f'.agents/skills/guide-{i}/SKILL.md', 'name': f'section_{i}',
             'symbol': f'.agents/skills/guide-{i}/SKILL.md::section_{i}', 'language': 'text',
             'kind': 'section', 'start': 1, 'end': 3, 'owner': None, 'edges': [], 'relations': [],
             'text': f'# 飞书登录鉴权指南 {i}\n飞书动态权限同步说明文档'}
            for i in range(42)
        ] + [
            {'id': 42 + j, 'path': f'server/auth/auth_{j}.ts', 'name': f'syncFeishuAuth{j}',
             'symbol': f'server/auth/auth_{j}.ts::syncFeishuAuth{j}', 'language': 'typescript',
             'kind': 'function', 'start': 1, 'end': 4, 'owner': None, 'edges': [], 'relations': [],
             'text': f'export function syncFeishuAuth{j}(token: string) {{\n  const ok = verify(token);\n  return ok;\n}}'}
            for j in range(6)
        ]
        vecs = np.ones((len(mixed_units), 4), dtype=np.float32)
        # Make doc embeddings slightly higher so docs would fill top-40 without backfill.
        vecs[:42] *= 1.2
        mixed_eng = EvidenceEngine(mixed_units, vecs, 'http://embed',
                                   {'baseUrl': 'http://rank', 'model': 't', 'apiKey': 'k', 'api': 'rerank-batch'})
        def doc_bias_model(url, body, *args):
            if 'input' in body:
                return {'data': [{'index': i, 'embedding': [1., 0., 0., 0.]} for i in range(len(body['input']))]}
            return {'results': [{'index': i, 'query_index': q, 'document_index': d,
                                 'relevance_score': 0.95 if '.agents/' in body['documents'][d] else 0.75}
                                for i, (q, d) in enumerate(body['pairs'])]}
        with patch('evidence.post', side_effect=doc_bias_model):
            impl_ctx, _ = mixed_eng.search(
                {'intent': '飞书登录鉴权和成员权限同步是怎么做的', 'facets': [{'question': '飞书登录鉴权和成员权限同步是怎么做的', 'terms': []}]},
                budget=600)
            self.assertIn('server/auth/auth_0.ts', impl_ctx)
            self.assertIn('server/auth/auth_5.ts', impl_ctx)
            doc_ctx, _ = mixed_eng.search(
                {'intent': '查找飞书鉴权规范文档', 'facets': [{'question': '查找飞书鉴权规范文档', 'terms': []}]},
                budget=400)
            self.assertIn('.agents/skills/', doc_ctx)

        # 5. Chinese coordinated queries split into independent sub-topics
        p_gy = plan_query('观远卡片查询、筛选条件组装和 CSV 合并导出的核心逻辑在哪里')
        self.assertEqual(len(p_gy['facets']), 3)
        self.assertTrue(any('CSV' in f['question'] for f in p_gy['facets']))
        p_ps = plan_query('压力分布原始数据是怎么解析、分阶段（phases）并计算各项睡眠压力指标（metrics）的')
        self.assertEqual(len(p_ps['facets']), 3)
        p_is = plan_query('岗位卡片草稿和审批修改记录（card-change）的流转逻辑在哪里')
        self.assertEqual(len(p_is['facets']), 2)
        # Condition-stripped single clause still splits on 或者; 5+ topic mega-queries stay intact
        p_five = plan_query('后端 Celery 异步队列、环境变量配置、数据库连接池、Docker 镜像以及 GitHub CI 测试工作流分别在哪里定义？')
        self.assertEqual(len(p_five['facets']), 1)
        p_cond = plan_query('接口请求遇到登录态过期或 401 时，哪些地方会检测失效、自动续期刷新或者拉起浏览器重新登录？')
        self.assertEqual(len(p_cond['facets']), 3)
        # Executable config/schema files count as implementation, while prose docs stay documentation
        from evidence import source_role
        self.assertEqual(source_role({'path': 'server/database/migrations/0008_rls.sql', 'language': 'text'}), 'implementation')
        self.assertEqual(source_role({'path': 'server/capabilities/job-card-extract.json', 'language': 'text'}), 'implementation')
        self.assertEqual(source_role({'path': '.github/workflows/test.yml', 'language': 'text'}), 'implementation')
        self.assertEqual(source_role({'path': 'Dockerfile', 'language': 'text'}), 'implementation')
        self.assertEqual(source_role({'path': 'package.json', 'language': 'text'}), 'documentation')
        self.assertEqual(source_role({'path': 'docs/ARCHITECTURE.md', 'language': 'text'}), 'documentation')

        # 7. Pillar 2 (LLM planner with cache, ASCII code_terms filter & fallback) + Pillar 3 (explicit path/glob links & backend scope)
        calls = {'n': 0}
        def fake_llm(url, body, key, timeout=5):
            calls['n'] += 1
            return {'choices': [{'message': {'content': '{"facets":["Celery 队列","数据库连接池","GitHub CI"],"code_terms":["celery_app","session",".github/workflows","数据库连接池"]}'}}]}
        llm_cfg = {'baseUrl': 'http://planner.local/v1', 'apiKey': 'k', 'model': 'fast-test', 'timeoutMs': 1000}
        p1 = plan_query('Celery、数据库连接池和 CI 在哪', llm_config=llm_cfg, post_fn=fake_llm)
        p2 = plan_query('Celery、数据库连接池和 CI 在哪', llm_config=llm_cfg, post_fn=fake_llm)
        self.assertEqual(calls['n'], 1, 'LLM planner should cache repeated queries')
        self.assertEqual(p1['planner'], 'llm')
        self.assertEqual(len(p1['facets']), 3)
        self.assertIn('.github/workflows', p1['codeTerms'])
        self.assertNotIn('数据库连接池', p1['codeTerms'])
        # Fallback cleanly if LLM planner fails
        p_err = plan_query('普通查询 fallback 测试', llm_config=llm_cfg, post_fn=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('boom')))
        self.assertEqual(p_err['intent'], '普通查询 fallback 测试')
        self.assertEqual(p_err['codeTerms'], [])

        # Pillar 3: explicit path/glob references (including dot-prefixed paths) + backend-only scope
        from languages import _link_explicit_path_references
        from evidence import requested_backend_only, is_frontend_path
        link_units = [
            {'id': 0, 'path': 'server/ports.ts', 'text': '// config in server/capabilities/*.json and .github/workflows/test.yml\nexport const x = 1;', 'relations': [], 'edges': []},
            {'id': 1, 'path': 'server/capabilities/card-draft.json', 'text': '{"id":"card-draft"}', 'relations': [], 'edges': []},
            {'id': 2, 'path': 'server/capabilities/job-extract.json', 'text': '{"id":"job-extract"}', 'relations': [], 'edges': []},
            {'id': 3, 'path': '.github/workflows/test.yml', 'text': 'name: test', 'relations': [], 'edges': []},
            {'id': 4, 'path': 'server/other.ts', 'text': 'export const y = 2;', 'relations': [], 'edges': []},
        ]
        _link_explicit_path_references(link_units)
        self.assertEqual(link_units[0]['edges'], [1, 2, 3])
        self.assertTrue(all(r['resolution'] == 'explicit-path-reference' for r in link_units[0]['relations']))
        self.assertTrue(requested_backend_only('后端 Celery 队列和数据库连接池在哪'))
        self.assertFalse(requested_backend_only('前后端完整链路在哪里'))
        self.assertTrue(is_frontend_path('client/src/pages/Home.tsx'))
        self.assertFalse(is_frontend_path('server/api/home.ts'))

        # 6. File-diversity backfill + per-file soft cap + scripts/ deprioritization
        giant_units = [
            {'id': i, 'path': 'shared/giant.ts', 'name': f'giantFn{i}', 'symbol': f'shared/giant.ts::giantFn{i}',
             'language': 'typescript', 'kind': 'function', 'start': i * 10 + 1, 'end': i * 10 + 8, 'owner': None, 'edges': [], 'relations': [],
             'text': f'export function giantFn{i}() {{\n' + '  const line = "payload_work";\n' * 8 + '  return line;\n}'}
            for i in range(45)
        ] + [
            {'id': 45, 'path': 'scripts/batch_tmp.py', 'name': 'run_batch', 'symbol': 'scripts/batch_tmp.py::run_batch',
             'language': 'python', 'kind': 'function', 'start': 1, 'end': 4, 'owner': None, 'edges': [], 'relations': [],
             'text': 'def run_batch():\n    x = 1\n    return x'},
            {'id': 46, 'path': 'server/core_store.ts', 'name': 'saveCore', 'symbol': 'server/core_store.ts::saveCore',
             'language': 'typescript', 'kind': 'function', 'start': 1, 'end': 4, 'owner': None, 'edges': [], 'relations': [],
             'text': 'export function saveCore() {\n  const ok = true;\n  return ok;\n}'},
        ]
        gvecs = np.ones((len(giant_units), 4), dtype=np.float32)
        gvecs[:45] *= 1.15  # Giant file dominates raw top-40 dense recall
        g_eng = EvidenceEngine(giant_units, gvecs, 'http://embed',
                               {'baseUrl': 'http://rank', 'model': 't', 'apiKey': 'k', 'api': 'rerank-batch'})
        def equal_rerank(url, body, *args):
            if 'input' in body:
                return {'data': [{'index': i, 'embedding': [1., 0., 0., 0.]} for i in range(len(body['input']))]}
            return {'results': [{'index': i, 'query_index': q, 'document_index': d, 'relevance_score': 0.92}
                                for i, (q, d) in enumerate(body['pairs'])]}
        with patch('evidence.post', side_effect=equal_rerank):
            g_ctx, g_dbg = g_eng.search(
                {'intent': '核心存储逻辑在哪里', 'facets': [{'question': '核心存储逻辑在哪里', 'terms': []}]},
                budget=3200)
            self.assertIn('Path: server/core_store.ts', g_ctx)
            core_pos = next(idx for idx, r in enumerate(g_dbg['selected']) if giant_units[r['id']]['path'] == 'server/core_store.ts')
            script_pos = next((idx for idx, r in enumerate(g_dbg['selected']) if giant_units[r['id']]['path'] == 'scripts/batch_tmp.py'), 999)
            self.assertLess(core_pos, script_pos)


if __name__ == '__main__':
    unittest.main()
