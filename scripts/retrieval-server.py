"""Authenticated, persistent retrieval worker; model inference stays remote."""
from collections import OrderedDict
import hashlib
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
from socketserver import TCPServer
import sys
import threading
import time
from urllib.request import urlopen
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'retrieval'))
from evidence import EvidenceEngine, VERSION, normalize_path_prefix
from planning import plan_query
from live import LiveIndex, IndexUnavailable
from writer_lock import WriterBusy
from cancellation import RequestScope, Cancelled, check
from urllib.parse import urlsplit, parse_qs
from shared_worker import SharedWorker


class LoopbackHTTPServer(ThreadingHTTPServer):
    def server_bind(self):
        # This worker binds a numeric loopback address; reverse DNS is unnecessary.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address



def serve(config):
    initialized = time.monotonic()
    live = LiveIndex(config).start() if config.get('root') else None
    shared = SharedWorker(config) if config.get('shared') and live else None
    state = Path(config['state'])
    if live:
        index, retrieval = None, None
    else:
        units = json.loads((state / 'units.json').read_text())
        index = json.loads((state / 'metadata.json').read_text())
        retrieval = EvidenceEngine(units, np.load(state/'vectors.npy'), config['embeddingUrl'], config['reranker'], config['embeddingKey'])
    health = {'status':'ready','engine':VERSION,'index':index,'queryCache':False,
        'initializationMs':round((time.monotonic()-initialized)*1000),
        'sourceSha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['src/retrieval/engine.py','src/retrieval/batched.py','src/retrieval/routed.py','src/retrieval/evidence.py','src/retrieval/planning.py','src/retrieval/reranker.py','scripts/retrieval-server.py',
             'src/retrieval/languages/__init__.py','src/retrieval/languages/schema.py',
             'src/retrieval/languages/text.py','src/retrieval/languages/files.py',
             'src/retrieval/languages/python.py','src/retrieval/languages/python_calls.py','src/retrieval/languages/go.py','src/retrieval/languages/go_ast.go','src/retrieval/languages/go_types.go',
             'src/retrieval/languages/typescript.py',
             'src/retrieval/languages/typescript.mjs','package.json','package-lock.json']
            if name != 'package-lock.json' or (ROOT/name).is_file()}}
    model_base = config['reranker']['baseUrl'].removesuffix('/v1')
    if not live:
        with urlopen(model_base+'/healthz',timeout=10) as response:
            health['reranker'] = json.load(response)
    query_concurrency = config.get('queryConcurrency', 4)
    if type(query_concurrency) is not int or not 1 <= query_concurrency <= 16:
        raise ValueError('Query concurrency must be an integer from 1 to 16')
    queue_wait_seconds = float(config.get('queueWaitSeconds', 60))
    if not 1 <= queue_wait_seconds <= 180:
        raise ValueError('Query queue wait must be between 1 and 180 seconds')
    query_cache_size = config.get('queryCacheSize', 64)
    if type(query_cache_size) is not int or not 0 <= query_cache_size <= 512:
        raise ValueError('Query cache size must be an integer from 0 to 512')
    fallback_on_updating = bool(config.get('fallbackOnUpdating', False))
    query_slots = threading.BoundedSemaphore(query_concurrency)
    slots = threading.BoundedSemaphore(max(16, query_concurrency * 4))
    cache_lock = threading.Lock()
    query_cache = OrderedDict()
    cache_identity = [None]

    def cache_get(identity, query, budget, path_prefix=''):
        if query_cache_size <= 0:
            return None
        key = (identity, query, budget, path_prefix)
        with cache_lock:
            if cache_identity[0] != identity:
                return None
            hit = query_cache.get(key)
            if hit is not None:
                query_cache.move_to_end(key)
            return hit

    def cache_put(identity, query, budget, path_prefix, raw, debug):
        if query_cache_size <= 0:
            return
        key = (identity, query, budget, path_prefix)
        with cache_lock:
            if cache_identity[0] != identity:
                query_cache.clear()
                cache_identity[0] = identity
            query_cache[key] = (raw, debug)
            query_cache.move_to_end(key)
            while len(query_cache) > query_cache_size:
                query_cache.popitem(last=False)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/healthz':
                return self.reply(200, {'status':'running','engine':VERSION,'mode':'live'} if live else health)
            if urlsplit(self.path).path == '/status':
                if not secrets.compare_digest(self.headers.get('Authorization',''), 'Bearer '+config['serviceKey']):
                    return self.reply(401, {'error':'Unauthorized'})
                try:
                    params = parse_qs(urlsplit(self.path).query, keep_blank_values=True, max_num_fields=3)
                    if set(params)-{'path', 'limit', 'cursor'} or any(len(values) != 1 for values in params.values()):
                        raise ValueError('Unknown or repeated status parameters')
                    if params and 'path' not in params:
                        raise ValueError('Coverage pagination requires path')
                    result = live.status() if live else {'status':'ready','mode':'frozen','generation':index}
                    if 'path' in params:
                        if not live:
                            raise ValueError('Coverage checks require a live workspace index')
                        with RequestScope(timeout=30, connection=self.connection):
                            result['coverage'] = live.coverage(params['path'][0],
                                limit=int(params.get('limit', ['50'])[0]), cursor=params.get('cursor', [None])[0])
                    return self.reply(200, result)
                except ValueError as error:
                    return self.reply(422, {'error': str(error)})
                except Cancelled:
                    return self.reply(503, {'error': 'Coverage check cancelled or timed out'})
                except (OSError, KeyError, TypeError):
                    return self.reply(503, {'error': 'Coverage inventory unavailable; retry later'})
            self.reply(404,{'error':'Not found'})

        def do_POST(self):
            if shared and self.path in ('/lease', '/release'):
                if not secrets.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + config['serviceKey']):
                    return self.reply(401, {'error': 'Unauthorized'})
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 1 <= length <= 4096:
                        raise ValueError('Invalid body size')
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError('Invalid lease')
                except (ValueError, TypeError):
                    return self.reply(422, {'error': 'Invalid lease request'})
                return self.reply(*shared.lease(body, release=self.path == '/release'))
            if self.path!='/search':
                return self.reply(404,{'error':'Not found'})
            if not secrets.compare_digest(self.headers.get('Authorization',''), 'Bearer '+config['serviceKey']):
                return self.reply(401,{'error':'Unauthorized'})
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 1<=length<=32768:
                    raise ValueError('Invalid body size')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body,dict) or set(body)-{'query','budget','trace','freshnessWaitMs','requestTimeoutMs','pathPrefix'}:
                    raise ValueError('Unknown fields')
                query,budget = body.get('query'),body.get('budget',8000)
                wait_ms = body.get('freshnessWaitMs', 30000)
                request_ms = body.get('requestTimeoutMs', 180000)
                raw_prefix = body.get('pathPrefix', '')
                if raw_prefix is None:
                    raw_prefix = ''
                if not isinstance(raw_prefix, str) or len(raw_prefix) > 512:
                    raise ValueError('Invalid path prefix')
                path_prefix = normalize_path_prefix(raw_prefix)
                if type(request_ms) is not int or not 1 <= request_ms <= 180000:
                    raise ValueError('Invalid request deadline')
                if type(wait_ms) is not int or not 0 <= wait_ms <= 120000:
                    raise ValueError('Invalid freshness wait')
                if not isinstance(query,str) or not query.strip() or len(query)>8192 or type(budget) is not int or not 256<=budget<=8000 or type(body.get('trace',False)) is not bool:
                    raise ValueError('Invalid search input')
            except (ValueError,TypeError):
                return self.reply(422,{'error':'Expected query text and a token budget between 256 and 8000'})
            start = time.monotonic()
            if not slots.acquire(blocking=False):
                return self.reply(429, {'error': 'Retrieval queue is full; retry later'})
            if shared and not shared.enter():
                slots.release()
                return self.reply(503, {'error': 'Worker is stopping'})
            acquired = False
            using_index = False
            scope = RequestScope(request_ms/1000, self.connection)
            scope.__enter__()
            try:
                if live:
                    live.enter_query()
                    using_index = True
                # Wait for index readiness before occupying a search execution slot
                # so concurrent cold-start queries wait together instead of timing out.
                generation = live.current(wait_ms/1000) if live else None
                engine = generation.engine if live else retrieval
                use_cache = bool(live and engine is not None and not body.get('trace') and query_cache_size > 0)
                cached = cache_get(generation.identity, query, budget, path_prefix) if use_cache else None
                if cached is not None:
                    raw, debug = cached
                    check()
                    live.verify(generation)
                    response = {'context':raw,'tokens':debug['tokens'],'engine':VERSION,
                        'retrievalMs':0,'queueMs':0,
                        'serverElapsedMs':round((time.monotonic()-start)*1000),'queryCache':True,
                        'index': {'mode':'live','identity':generation.identity,'freshness':'verified-after-search',
                                  'completedAt':generation.info['completedAt'],
                                  'degradedFiles':generation.info.get('degradedFiles', 0)}}
                    return self.reply(200,response)
                queue_start = time.monotonic()
                while not acquired:
                    check()
                    acquired = query_slots.acquire(timeout=.05)
                    if not acquired and time.monotonic()-queue_start >= queue_wait_seconds:
                        return self.reply(429, {'error': f'Retrieval queue wait exceeded {queue_wait_seconds:g} seconds; retry later'})
                check()
                queued = round((time.monotonic()-queue_start)*1000)
                cached = cache_get(generation.identity, query, budget, path_prefix) if use_cache else None
                if cached is not None:
                    raw, debug = cached
                    check()
                    live.verify(generation)
                    response = {'context':raw,'tokens':debug['tokens'],'engine':VERSION,
                        'retrievalMs':0,'queueMs':queued,
                        'serverElapsedMs':round((time.monotonic()-start)*1000),'queryCache':True,
                        'index': {'mode':'live','identity':generation.identity,'freshness':'verified-after-search',
                                  'completedAt':generation.info['completedAt'],
                                  'degradedFiles':generation.info.get('degradedFiles', 0)}}
                    return self.reply(200,response)
                if engine is None:
                    raw,debug = '', {'tokens':0,'elapsedMs':0}
                else:
                    kwargs = {'budget': budget}
                    if path_prefix:
                        kwargs['path_prefix'] = path_prefix
                    raw,debug = engine.search(plan_query(query), **kwargs)
                check()
                if live:
                    live.verify(generation)
                if use_cache:
                    cache_put(generation.identity, query, budget, path_prefix, raw, debug)
                response = {'context':raw,'tokens':debug['tokens'],'engine':VERSION,
                    'retrievalMs':debug['elapsedMs'],'queueMs':queued,
                    'serverElapsedMs':round((time.monotonic()-start)*1000),'queryCache':False,
                    'index': {'mode':'live','identity':generation.identity,'freshness':'verified-after-search',
                              'completedAt':generation.info['completedAt'],
                              'degradedFiles':generation.info.get('degradedFiles', 0)} if live else {'mode':'frozen'}}
                if body.get('trace'):
                    response['diagnostics'] = debug
                self.reply(200,response)
            except Cancelled:
                if time.monotonic() >= scope.deadline:
                    try:
                        self.reply(504, {'error': 'Request deadline exceeded'})
                    except OSError:
                        pass
            except (BrokenPipeError, ConnectionResetError):
                pass
            except IndexUnavailable as error:
                if live and fallback_on_updating and error.code == 'INDEX_UPDATING' and wait_ms > 0:
                    try:
                        raw, debug = live.lexical_fallback(query, budget=budget, path_prefix=path_prefix or None)
                        st = live.status()
                        return self.reply(200, {
                            'context': raw, 'tokens': debug['tokens'], 'engine': VERSION,
                            'retrievalMs': debug['elapsedMs'], 'queueMs': 0,
                            'serverElapsedMs': round((time.monotonic()-start)*1000),
                            'queryCache': False, 'fallback': True,
                            'index': {'mode': 'live', 'status': st.get('status', 'updating'),
                                      'freshness': 'lexical-fallback-while-indexing',
                                      'progress': st.get('progress'), 'degradedFiles': 0},
                        })
                    except Exception:
                        pass
                self.reply(503,{'error':str(error),'code':error.code,
                               'retryable':error.code == 'INDEX_UPDATING','index':live.status()})
            except Exception as error:
                print(json.dumps({'event':'search-failed','type':type(error).__name__}),flush=True)
                self.reply(502,{'error':'Retrieval or model request failed'})
            finally:
                scope.__exit__(None, None, None)
                if acquired:
                    query_slots.release()
                if using_index:
                    live.leave_query()
                slots.release()
                if shared:
                    shared.leave()

    server = LoopbackHTTPServer(('127.0.0.1',config.get('port',23505)),Handler)
    server.daemon_threads = True
    if shared:
        shared.publish(server.server_port)
        shared.monitor(server, busy=lambda: live.building)
    try:
        print(json.dumps({'listening':f'http://127.0.0.1:{server.server_port}',
                          'health':{'status':'running','mode':'live'} if live else health}),flush=True)
    except OSError as error:
        # Another client may already have attached through discovery when the
        # launcher disappears. Its closed startup pipe must not kill that writer.
        if not shared or error.errno not in (errno.EPIPE, errno.EINVAL):
            raise
    if shared:
        # Shared workers outlive their launching MCP process and its stdio pipes.
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if shared:
            shared.close()
        if live:
            live.close()


if __name__ == '__main__':
    try:
        serve(json.loads(sys.stdin.readline()))
    except Exception as error:
        code = 'INDEX_LOCKED' if isinstance(error, WriterBusy) else 'STARTUP_FAILED'
        # Only known-safe diagnostics cross the startup protocol; never serialize config or keys.
        message = str(error) if isinstance(error, WriterBusy) else type(error).__name__
        print(json.dumps({'startupError': {'code': code, 'message': message}}), flush=True)
        sys.exit(1)
