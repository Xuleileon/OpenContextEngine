"""Deterministic behavior facets; every facet retains its full query context in retrieval."""
import re

_CN_COORD_SPLIT = re.compile(
    r'[、]|(?<=[\u4e00-\u9fffA-Za-z0-9）)])\s*(?:以及|并且|或者|(?<![总求平调])和|(?<![参给赋授])与|(?<!合)并(?=(?:计算|生成|写入|返回|保存|更新|同步|导出|过滤|校验|检查|记录|处理|展示|删除|触发|执行|解析|构建|分发|通知)))\s*(?=[\u4e00-\u9fffA-Za-z0-9（(])'
)


def plan_query(query):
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
    return {'intent': query, 'facets': [{'question': part, 'terms': re.findall(r'[A-Za-z][A-Za-z0-9_]*|[\u4e00-\u9fff]{2,}', part)}
                                      for part in facets]}
