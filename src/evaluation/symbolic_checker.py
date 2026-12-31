"""Bounded arithmetic grammar. Never evaluate Python provided by a model."""
import ast
import re
from fractions import Fraction
import sympy as sp


def normalize(raw):
    if not isinstance(raw, str) or len(raw)>160:
        return None
    s = raw.strip().strip('$').strip().replace('−','-').replace('×','*')
    for key in (r'\left',r'\right',r'\,',r'\!',r'\ '):
        s=s.replace(key,'')
    s=s.replace(r'\cdot','*').replace(r'\times','*').replace('^','**')
    s=re.sub(r'(?<=\d),(?=\d{3}(?:,|$))','',s)
    for _ in range(8):
        s=re.sub(r'\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}',r'((\1)/(\2))',s)
        s=re.sub(r'\\sqrt\{([^{}]+)\}',r'sqrt(\1)',s)
    s=s.replace(r'\%','%').strip()
    if s.endswith('%'):
        s='('+s[:-1]+')/100'
    if not re.fullmatch(r'[0-9sqrt.()+*/ \t-]+',s):
        return None

    def val(x):
        if isinstance(x,ast.Constant) and type(x.value) in (int,float):
            return sp.Rational(ast.get_source_segment(s,x))
        if isinstance(x,ast.UnaryOp) and isinstance(x.op,(ast.USub,ast.UAdd)):
            return (-1 if isinstance(x.op,ast.USub) else 1)*val(x.operand)
        if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='sqrt' and len(x.args)==1:
            v=val(x.args[0])
            if v.is_Rational and v>=0 and len(str(v))<=16:
                return sp.sqrt(v)
        if isinstance(x,ast.BinOp):
            a,b=val(x.left),val(x.right)
            if isinstance(x.op,ast.Add):
                return a+b
            if isinstance(x.op,ast.Sub):
                return a-b
            if isinstance(x.op,ast.Mult):
                return a*b
            if isinstance(x.op,ast.Div) and b!=0:
                return a/b
            if isinstance(x.op,ast.Pow) and b.is_Integer and abs(b)<=10 and len(str(a))<28:
                return a**b
        raise ValueError
    try:
        tree=ast.parse(s.strip(),mode='eval')
        if len(list(ast.walk(tree)))>44:
            return None
        v=sp.simplify(val(tree.body))
        if v.is_Rational and v.is_finite:
            return str(Fraction(int(v.p),int(v.q)))
    except (TypeError,ValueError,SyntaxError,ArithmeticError,RecursionError):
        pass
    return None


def equivalent(a,b):
    x=normalize(a)
    return x is not None and x==normalize(b)
