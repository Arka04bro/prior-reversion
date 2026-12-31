"""Optional external replication adapter. Never mix these rows into paired inference."""
import json
from pathlib import Path


def external_items(path, levels=(3,4,5)):
    for line in Path(path).read_text(encoding='utf8').splitlines():
        obj = json.loads(line)
        if int(obj['level']) in levels:
            yield dict(external_id=obj['unique_id'], problem_text=obj['problem'],
                       external_answer=obj['answer'], level=int(obj['level']))
