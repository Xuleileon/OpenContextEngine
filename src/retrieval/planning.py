"""Deterministic behavior facets with optional fast LLM query expansion & rewrite."""
from collections import OrderedDict
import json
import re
import threading

_CN_COORD_SPLIT = re.compile(
    r'[、]|(?<=[\u4e00-\u9fffA-Za-z0-9）)])\s*(?:以及|并且|或者|(?<![总求平调])和|(?<![参给赋授])与|(?<!合)并(?=(?:计算|生成|写入|返回|保存|更新|同步|导出|过滤|校验|检查|记录|处理|展示|删除|触发|执行|解析|构建|分发|通知)))\s*(?=[\u4e00-\u9fffA-Za-z0-9（(])'
)
_PLAN_CACHE_LOCK = threading.Lock()
_PLAN_CACHE = OrderedDict()
_PLAN_CACHE_MAX = 128

_LLM_PLANNER_PROMPT = (
    'You are a code search query planner. Given a developer question (Chinese or English), '
    'return ONLY compact valid JSON with two keys: {"facets": [...], "code_terms": [...]}.\n'
    'Rules:\n'
    '- "facets": split multi-part questions into 2 to 4 concise, non-overlapping sub-queries (1 item if single topic). '
    'Do NOT split synonyms or a single condition into two facets (e.g. keep "expired login or 401" as one facet). '
    'If the question lists 5+ targets, group closely related targets so ALL targets are covered across 4 facets. '
    'Preserve exact identifiers/filenames from the user query.\n'
    '- "code_terms": 4 to 8 ASCII English code identifiers, filenames, directory names, or config paths '
    'likely to appear in source code (e.g. "sqlalchemy", "session", "celery_app", ".github/workflows", "Dockerfile", "capabilities", "rls", "migration"). '
    'Do NOT put Chinese words in "code_terms".\n'
    '- Output ONLY raw JSON. No markdown fences, no explanation.'
)


def plan_query(query, *, llm_config=None, post_fn=None):
    # Keep conditions in the intent, but do not spend a facet on a condition
    # such as "when a user reopens a chat" without its requested behavior.
    parts = [part.strip() for part in re.split(
        r'[:：;；，]|,\s+(?=how|which|why|where|what)|\s+and\s+(?=how|which|why|where|what|preserve|restore|validate|enforce|handle|load|save|reject|filter|check|merge|retain|stop)',
        query, flags=re.I) if len(part.strip()) > 7]
    actionable = [part for part in parts if not re.match(r'^(when|if|after|before|unless|given)\b', part, re.I)
                  and not (part.endswith('时') and not re.search(r'如何|怎么|哪里|怎样', part))]
    if len(actionable) <= 1 and len(parts) <= 4:
        # Split Chinese coordinated sub-topics ("A、B和C" / "A或者B" / "A并B") even after
        # stripping a leading condition ("...时，...").
        target = actionable[0] if len(actionable) == 1 else query
        sub = [p.strip() for p in _CN_COORD_SPLIT.split(target) if len(p.strip()) >= 4]
        if 1 < len(sub) <= 4:
            actionable = sub
    facets = actionable if 1 < len(actionable) <= 4 else [query]
    fallback = {'intent': query, 'facets': [{'question': part, 'terms': re.findall(r'[A-Za-z][A-Za-z0-9_]*|[\u4e00-\u9fff]{2,}', part)}
                                            for part in facets], 'codeTerms': []}
    if not llm_config or not llm_config.get('baseUrl') or not llm_config.get('model'):
        return fallback
    return _plan_with_llm(query, fallback, llm_config, post_fn)


def _extract_json_object(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```[a-zA-Z]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end <= start:
        return None
    return json.loads(text[start:end + 1])


def _plan_with_llm(query, fallback, llm_config, post_fn):
    cache_key = (llm_config.get('baseUrl'), llm_config.get('model'), query)
    with _PLAN_CACHE_LOCK:
        hit = _PLAN_CACHE.get(cache_key)
        if hit is not None:
            _PLAN_CACHE.move_to_end(cache_key)
            return hit
    if post_fn is None:
        from engine import post as post_fn
    timeout = max(0.5, min(10.0, float(llm_config.get('timeoutMs', 6000)) / 1000.0))
    url = llm_config['baseUrl'].rstrip('/') + '/chat/completions'
    payload = {
        'model': llm_config['model'],
        'messages': [
            {'role': 'system', 'content': _LLM_PLANNER_PROMPT},
            {'role': 'user', 'content': query},
        ],
        'temperature': 0,
        'max_tokens': 280,
    }
    try:
        data = post_fn(url, payload, llm_config.get('apiKey', 'local-only'), timeout=timeout)
        content = (data['choices'][0]['message'].get('content') or '').strip()
        parsed = _extract_json_object(content)
        if not isinstance(parsed, dict):
            return fallback
        raw_facets = [str(f).strip() for f in parsed.get('facets', []) if isinstance(f, str) and len(str(f).strip()) >= 4]
        raw_terms = [str(t).strip() for t in parsed.get('code_terms', [])
                     if isinstance(t, str) and 2 <= len(str(t).strip()) <= 64 and re.search(r'[A-Za-z]', str(t))]
        dedup_facets = list(dict.fromkeys(raw_facets))[:4]
        dedup_terms = list(dict.fromkeys(raw_terms))[:10]
        chosen_facets = dedup_facets or [f['question'] for f in fallback['facets']]
        result = {
            'intent': query,
            'facets': [{'question': part, 'terms': re.findall(r'[A-Za-z][A-Za-z0-9_]*|[\u4e00-\u9fff]{2,}', part)}
                       for part in chosen_facets],
            'codeTerms': dedup_terms,
            'planner': 'llm',
        }
        with _PLAN_CACHE_LOCK:
            _PLAN_CACHE[cache_key] = result
            _PLAN_CACHE.move_to_end(cache_key)
            while len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
                _PLAN_CACHE.popitem(last=False)
        return result
    except Exception:
        # Strict fallback: never let a query planner timeout or error break code search.
        return fallback
