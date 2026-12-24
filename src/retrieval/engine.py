"""Language-neutral retrieval over snapshot-bound source units. Models are called over HTTP, never loaded.

AST spans, conservative static links, lexical/dense fusion, facet reranking and
whole-span packing are repository independent. No evaluation labels are read.
"""
from collections import Counter, OrderedDict, defaultdict
import hashlib
import http.client
import random
import socket
import ssl
import threading
from urllib.parse import urlsplit
from urllib.error import HTTPError
from cancellation import check, current
import json
import math
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import tiktoken

from languages import source_units, adapter_manifest

VERSION = 'structural-units-v2'
_CJK_RUN = re.compile(r'[\u4e00-\u9fff]+')
_QUOTED_LIT = re.compile(r'["\'“「『]([^"\'”」』\n]{2,80})["\'”」』]')
_PATH_LIT = re.compile(r'(?:/[A-Za-z0-9_.-]+){2,}|[A-Za-z0-9_-]+\.(?:tsx?|jsx?|mjs|cjs|py|go|rs|sql|vue|json|ya?ml|md)\b')
_IDENT_LIT = re.compile(r'\b(?:[a-z]+[A-Z][A-Za-z0-9]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,}|[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]{2,})\b')
_HTTP_POOL = defaultdict(list)
_HTTP_POOL_LOCK = threading.Lock()
_POOL_MAX_IDLE = 16
_POOL_IDLE_TTL = 45.0
_RETRYABLE_STATUS = {429, 502, 503, 504}
_MAX_ATTEMPTS = 5


def terms(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    tokens = re.findall(r'[a-z][a-z0-9]+', text.lower().replace('_', ' '))
    # Include overlapping CJK bigrams so Chinese strings/comments participate in BM25.
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i+2] for i in range(len(run) - 1))
    return tokens


def extract_literals(query):
    """Extract high-signal quoted strings, paths/filenames, and compound identifiers."""
    quoted = list(dict.fromkeys(m.strip().lower() for m in _QUOTED_LIT.findall(query) if len(m.strip()) >= 2))[:6]
    paths = list(dict.fromkeys(m.strip().lower() for m in _PATH_LIT.findall(query)))[:6]
    identifiers = list(dict.fromkeys(m.lower() for m in _IDENT_LIT.findall(query) if len(m) >= 5))[:8]
    return quoted, paths, identifiers


def _parse_retry_after(headers, fallback):
    value = headers.get('Retry-After') if headers else None
    if value:
        try:
            return min(8.0, max(0.2, float(value)))
        except ValueError:
            pass
    return fallback


def _checkout_connection(target, timeout):
    key = (target.scheme, target.hostname, target.port)
    now = time.monotonic()
    while True:
        with _HTTP_POOL_LOCK:
            bucket = _HTTP_POOL.get(key)
            entry = bucket.pop() if bucket else None
        if entry is None:
            break
        used_at, conn = entry
        if now - used_at >= _POOL_IDLE_TTL or conn.sock is None:
            conn.close()
            continue
        try:
            conn.timeout = timeout
            conn.sock.settimeout(timeout)
            return key, conn, True
        except OSError:
            conn.close()
    cls = http.client.HTTPSConnection if target.scheme == 'https' else http.client.HTTPConnection
    return key, cls(target.hostname, target.port, timeout=timeout), False


def _checkin_connection(key, conn):
    if conn.sock is None:
        conn.close()
        return
    with _HTTP_POOL_LOCK:
        bucket = _HTTP_POOL[key]
        if len(bucket) >= _POOL_MAX_IDLE:
            conn.close()
            return
        bucket.append((time.monotonic(), conn))


def _wait_retry(scope, delay):
    if scope:
        if scope.cancelled.wait(delay):
            check()
    else:
        time.sleep(delay)
    check()


def post(url, payload, key='local-only', timeout=120):
    check()
    target = urlsplit(url)
    if target.scheme not in ('http', 'https'):
        raise ValueError('Unsupported model URL')
    scope = current()
    path = (target.path or '/') + ('?'+target.query if target.query else '')
    body = json.dumps(payload).encode()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer '+key, 'Connection': 'keep-alive'}
    for attempt in range(_MAX_ATTEMPTS):
        check()
        remaining = min(timeout, max(.01, scope.deadline-time.monotonic())) if scope else timeout
        pool_key, connection, reused = _checkout_connection(target, remaining)
        unregister = lambda: None
        interrupted = [False]
        keep = False
        try:
            if connection.sock is None:
                connection.connect()
            sock = connection.sock
            def interrupt():
                interrupted[0] = True
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            if scope:
                unregister = scope.register(interrupt)
            check()
            connection.request('POST', path, body, headers)
            response = connection.getresponse()
            raw = response.read()
            if not 200 <= response.status < 300:
                status = response.status
                reason = response.reason
                resp_headers = response.headers
                if status in _RETRYABLE_STATUS and attempt + 1 < _MAX_ATTEMPTS and not interrupted[0]:
                    base_delay = 1.0 if status == 429 else 0.5
                    fallback = min(8.0, base_delay * (2 ** attempt)) + random.uniform(0, 0.3)
                    delay = _parse_retry_after(resp_headers, fallback)
                    left = (scope.deadline - time.monotonic()) if scope else timeout
                    if left > delay + 0.5:
                        unregister()
                        connection.close()
                        _wait_retry(scope, delay)
                        continue
                raise HTTPError(url, status, reason, resp_headers, None)
            result = json.loads(raw)
            check()
            keep = not interrupted[0] and not response.will_close
            return result
        except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError, ssl.SSLEOFError):
            check()
            if interrupted[0] or attempt + 1 >= _MAX_ATTEMPTS:
                raise
            # A pooled keep-alive socket or TLS handshake can be dropped by the remote edge; reconnect.
            if not reused:
                delay = 0.3 * (2 ** attempt) + random.uniform(0, 0.15)
                left = (scope.deadline - time.monotonic()) if scope else timeout
                if left <= delay + 0.5:
                    raise
                unregister()
                connection.close()
                _wait_retry(scope, delay)
        except ssl.SSLError:
            check()
            raise
        except Exception:
            check()
            raise
        finally:
            unregister()
            if keep:
                _checkin_connection(pool_key, connection)
            else:
                connection.close()


def document(u, limit=2200):
    return ('Path: ' + u['path'] + '\nSymbol: ' + u['name'] + '\n' + u['text'])[:limit]


class Engine:
    def __init__(self, units, vectors, embed_url, reranker, embedding_key='local-only', embedding_model='Qwen3-Embedding-4B', feature_cache=None):
        self.units, self.vectors = units, vectors
        self.embed_url, self.reranker = embed_url, reranker
        self.embedding_key = embedding_key
        self.embedding_model = embedding_model
        self.encoding = tiktoken.get_encoding('cl100k_base')
        self.postings = defaultdict(list)
        lengths, costs, next_features = [], [], {}
        for u in units:
            check()
            rendered = self.render(u)
            key = hashlib.sha256((u['name']+'\n'+rendered).encode()).hexdigest()
            feature = feature_cache.get(key) if feature_cache is not None else None
            if feature is None:
                feature = (Counter(terms((u['path'] + ' ' + u['name'] + ' ') * 3 + u['text'])),
                           len(self.encoding.encode_ordinary(rendered))+2)
            counts, cost = feature
            next_features[key] = feature
            costs.append(cost)
            lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((u['id'], frequency))
        self.lengths = np.asarray(lengths)
        self.average_length = max(1, self.lengths.mean())
        self.incoming = defaultdict(list)
        for u in units:
            check()
            for target in u['edges']:
                self.incoming[target].append(u['id'])
        self.costs = costs
        self._lower_paths = [u['path'].lower() for u in units]
        self._path_segments = [set(re.findall(r'[a-z0-9]{4,}', u['path'].lower())) for u in units]
        self._lower_names = [(u.get('name') or '').lower() for u in units]
        self._lower_texts = [u['text'].lower() for u in units]
        if feature_cache is not None:
            feature_cache.clear()
            feature_cache.update(next_features)

    @staticmethod
    def render(u):
        # Text units preserve Unicode separators inside a physical source line.
        lines = u['text'].split('\n') if u.get('language') in {'text', 'javascript', 'typescript', 'go'} else u['text'].splitlines()
        return f"Path: {u['path']}\n" + '\n'.join(f'{i}\t{line}' for i, line in
            enumerate(lines, u['start'])) + '\n'

    def lexical(self, query):
        scores = np.zeros(len(self.units))
        for term in set(terms(query)):
            check()
            matches = self.postings.get(term, [])
            if not matches:
                continue
            ids, tf = np.asarray(matches).T
            idf = math.log(1 + (len(self.units) - len(ids) + .5) / (len(ids) + .5))
            scores[ids] += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * self.lengths[ids] / self.average_length))
        # Exact quoted string, file/API path, path-segment, and compound identifier boost.
        quoted, paths, identifiers = extract_literals(query)
        seg_terms = [t for t in dict.fromkeys(re.findall(r'[a-z][a-z0-9]{4,}', query.lower()))
                     if t not in {'where', 'which', 'their', 'there', 'about', 'after', 'before', 'should', 'would', 'could', 'using', 'being', 'these', 'those'}][:6]
        if quoted or paths or identifiers or seg_terms:
            for uid in range(len(self.units)):
                boost = 0.0
                text_l = self._lower_texts[uid]
                if quoted:
                    for lit in quoted:
                        if lit in text_l:
                            boost += 6.0
                if paths:
                    path_l = self._lower_paths[uid]
                    for lit in paths:
                        if lit in path_l:
                            boost += 4.0
                        elif lit in text_l:
                            boost += 2.5
                if seg_terms:
                    segs = self._path_segments[uid]
                    for seg in seg_terms:
                        if seg in segs:
                            boost += 2.5
                if identifiers:
                    name_l = self._lower_names[uid]
                    for lit in identifiers:
                        if lit in name_l:
                            boost += 3.0
                        elif lit in text_l:
                            boost += 1.5
                if boost:
                    scores[uid] += boost
        return scores

    def rerank(self, query, ids):
        if not ids:
            return {}
        data = post(self.reranker['baseUrl'] + '/rerank', {'model': self.reranker['model'],
            'query': query, 'documents': [document(self.units[i], 5000) for i in ids]}, self.reranker['apiKey'])
        if len(data['results']) != len(ids):
            raise ValueError('Incomplete rerank response')
        return {ids[r['index']]: r['relevance_score'] for r in data['results']}

    def search(self, plan, budget=4000):
        start = time.monotonic()
        facets = plan['facets']
        queries = [plan['intent']] + [f['question'] for f in facets]
        embedded = post(self.embed_url + '/embeddings', {'model': self.embedding_model,
            'input': ['Instruct: Retrieve source code implementing the requested behavior.\nQuery: ' + q for q in queries]}, self.embedding_key)
        qvectors = np.asarray([r['embedding'] for r in sorted(embedded['data'], key=lambda r: r['index'])], dtype=np.float32)
        dense = self.vectors @ qvectors.T
        pools, fused = [], defaultdict(float)
        for col, query in enumerate(queries):
            lexical = self.lexical(query + (' ' + ' '.join(facets[col-1]['terms']) if col else ''))
            local = defaultdict(float)
            for scores in (dense[:, col], lexical):
                for rank, uid in enumerate(np.argsort(-scores)[:40]):
                    if scores[uid] > 0:
                        local[int(uid)] += 1 / (30 + rank)
            pool = sorted(local, key=local.get, reverse=True)[:28]
            pools.append(pool)
            for uid, score in local.items():
                fused[uid] += score
        facet_scores = []
        for query, pool in zip(queries, pools):
            facet_scores.append(self.rerank(query, pool))
        seeds = set()
        for scores in facet_scores:
            seeds.update(sorted(scores, key=scores.get, reverse=True)[:3])
        candidates = set().union(*(set(s) for s in facet_scores))
        expanded = set()
        for uid in seeds:
            # Only statically resolved links. Dynamic receivers are not guessed.
            neighbors = self.units[uid]['edges'] + self.incoming[uid]
            expanded.update(sorted(set(neighbors), key=lambda x: fused[x], reverse=True)[:10])
        candidates.update(expanded)
        ranked = sorted(candidates, key=lambda uid: max(s.get(uid, 0) for s in facet_scores) + min(.15, fused[uid]), reverse=True)
        retained = ranked[:80]
        # Ensure graph-only discoveries get a chance in the joint rerank.
        retained = list(dict.fromkeys(retained[:64] + sorted(expanded, key=lambda x: fused[x], reverse=True)[:16]))
        overall = self.rerank(plan['intent'], retained)
        # Score newly discovered graph spans against each facet, too.
        for col, facet in enumerate(facets, 1):
            missing = [uid for uid in retained if uid not in facet_scores[col]]
            facet_scores[col].update(self.rerank(facet['question'], missing))
        covered = np.zeros(len(facets))
        selected, spent, trace = [], 0, []
        available = set(retained)
        while available:
            choices = []
            for uid in available:
                if spent + self.costs[uid] > budget:
                    continue
                values = np.asarray([s.get(uid, 0) for s in facet_scores[1:]])
                # Diminishing coverage gain keeps later stages from being crowded out.
                gain = float(np.sum(values / (1 + covered))) / len(facets)
                gain = .7 * gain + .3 * overall.get(uid, 0)
                gain /= (max(120, self.costs[uid]) / 300) ** .35
                choices.append((gain, uid, values))
            if not choices:
                break
            gain, uid, values = max(choices, key=lambda item: (item[0], -item[1]))
            if gain < .015:
                break
            available.remove(uid)
            selected.append(uid)
            spent += self.costs[uid]
            covered += values
            trace.append({'id': uid, 'overall': overall.get(uid, 0), 'facets': values.tolist(),
                          'tokens': self.costs[uid], 'gain': gain, 'graphExpanded': uid in expanded})
        raw = '\n'.join(self.render(self.units[uid]) for uid in selected)
        return raw, {'elapsedMs': round((time.monotonic()-start)*1000), 'tokens': len(self.encoding.encode_ordinary(raw)),
            'candidateCount': len(candidates), 'rerankedCount': len(retained), 'expandedCount': len(expanded),
            'selected': trace, 'plan': plan}


def build_index(root, snapshot, state, embed_url):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    adapters = adapter_manifest(snapshot['files'], snapshot.get('languageOptions'))
    identity = hashlib.sha256((VERSION + json.dumps(snapshot, sort_keys=True)
                              + json.dumps(adapters, sort_keys=True)).encode()).hexdigest()
    metadata = state / 'metadata.json'
    if metadata.exists() and json.loads(metadata.read_text())['identity'] == identity:
        return json.loads((state / 'units.json').read_text()), np.load(state / 'vectors.npy'), {
            **json.loads(metadata.read_text()), 'cacheHit': True}
    start = time.monotonic()
    selection = {}
    units = source_units(root, snapshot['files'], language_options=snapshot.get('languageOptions'), report=selection)
    if not units:
        raise ValueError('No indexable nonempty source text in snapshot')
    vectors = []
    for offset in range(0, len(units), 64):
        result = post(embed_url + '/embeddings', {'model': 'Qwen3-Embedding-4B',
            'input': [document(u) for u in units[offset:offset+64]]}, timeout=300)
        rows = sorted(result['data'], key=lambda r: r['index'])
        vectors.extend(r['embedding'] for r in rows)
        if offset % 512 == 0:
            print(json.dumps({'stage': 'indexing', 'done': len(vectors), 'total': len(units)}), flush=True)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(units), 1024) or not np.isfinite(matrix).all():
        raise ValueError('Invalid index vectors')
    (state / 'units.json').write_text(json.dumps(units))
    np.save(state / 'vectors.npy', matrix)
    summary = {'identity': identity, 'version': VERSION, 'units': len(units),
        'files': len(snapshot['files']), 'nonemptyFiles': len({u['path'] for u in units}),
        'selection': selection,
        'languageAdapters': adapters, 'languageUnits': dict(Counter(u['language'] for u in units)),
        'resolvedEdges': sum(len(u['edges']) for u in units), 'indexingMs': round((time.monotonic()-start)*1000), 'cacheHit': False}
    metadata.write_text(json.dumps(summary, indent=2))
    return units, matrix, summary
