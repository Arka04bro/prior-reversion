"""All responses are synthetic software-test fixtures."""
import pytest
from src.evaluation.symbolic_checker import normalize,equivalent
from src.evaluation.answer_extraction import extract
from src.inference.behavioral_prior import classify, estimate, neutral_prompt
from src.datasets.generator import generate


@pytest.mark.parametrize('s,gold',[(r'\boxed{\frac{10}{66}}','5/33'),(r'\boxed{25\%}','1/4'),
                      ('Final answer: 0.50','1/2'),(r'\boxed{\sqrt{16}+2^3}','12'),
                      (r'\boxed{\dfrac{1}{\frac{3}{2}}}','2/3'),(r'\boxed{1,024}','1024')])
def test_exact(s,gold):
    assert extract(s)==(gold,'valid')


@pytest.mark.parametrize('s',['1/0','NaN','2**10000','eval("42")','True',"__import__('os')",r'\sqrt{-4}'])
def test_rejected(s):
    assert normalize(s) is None


def test_no_numeral_mining():
    assert extract('I considered 7 but am uncertain.')[0] is None
    assert extract(r'\boxed{1}\boxed{2}')[1]=='ambiguous'
    assert extract(r'\boxed{5',False)[1]=='extraction_failure'
    assert extract(r'\boxed{5}',True)[0] is None
    assert equivalent('25/50','50%') and not equivalent('.333','1/3')


def test_neutral():
    a=generate()[0]
    for x in generate()[::2]:
        assert len({neutral_prompt(x,i,4) for i in range(4)})==4
    assert a['constraint_a'] not in neutral_prompt(a,0,1)
    assert classify(a,r'\boxed{210}')[0]=='constraint_A'
    assert classify(a,r'\boxed{35}')[0]=='constraint_B'
    assert classify(a,r'It depends on order. \boxed{35}')[0]=='explicitly_ambiguous'
    assert classify(a,r'\boxed{210} and \boxed{35}')[0]=='both_interpretations'
    assert classify(a,r'with order ignored \boxed{210}')[0]=='other'
    assert classify(a,r'\boxed{210}',True)[0]=='extraction_failure'
    p=estimate([dict(label=l,review=False) for l in ['constraint_A','constraint_B','explicitly_ambiguous','other']])
    assert p['P_A']==.5 and p['preferred'] is None and p['S']==0 and p['ambiguous']==.25
    assert estimate([])['P_A'] is None
