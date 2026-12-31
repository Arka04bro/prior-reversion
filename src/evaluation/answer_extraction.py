import re
from .symbolic_checker import normalize

AMBIG = re.compile(r'\b(ambiguous|ambiguity|underspecified|under[- ]specified|not (?:specified|stated|clear|enough information)|insufficient information|depends on|cannot (?:determine|be determined)|unclear|either interpretation|two possible|no unique|does not specify)\b',re.I)


def boxes(text):
    found=[]
    for m in re.finditer(r'\\(?:boxed|fbox)\s*\{',text):
        depth=1
        for i in range(m.end(),len(text)):
            depth+=(text[i]=='{')-(text[i]=='}')
            if not depth:
                found.append(text[m.end():i])
                break
        else:
            found.append(None)
    return found


def extract(text, truncated=False):
    if truncated:
        return None,'truncated'
    if AMBIG.search(text):
        return None,'ambiguous'
    items=boxes(text)
    if not items:
        # Only standalone answer lines. Never search arbitrary strings for a gold number.
        line=text.strip().splitlines()[-1] if text.strip() else ''
        line=re.sub(r'^(?:the )?(?:final )?answer(?: is|:)\s*','',line.strip('* '),flags=re.I)
        if not line or not re.search(r'\d',line):
            return None,'extraction_failure'
        items=[line.rstrip('.')]
    if None in items:
        return None,'extraction_failure'
    answers={normalize(s) for s in items}
    if None in answers:
        return None,'symbolic_failure'
    if len(answers)!=1:
        return None,'ambiguous'
    return answers.pop(),'valid'
