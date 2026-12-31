"""Only the marked span varies within a pair. Each template has two settings."""
from fractions import Fraction as F
from itertools import product, combinations
from math import comb, perm, isqrt

CATEGORIES = ['combinatorics', 'probability', 'quantifiers', 'domain', 'boundary']
ORDER = ('with order significant', 'with order ignored', '')
REPEAT = ('with repetition allowed', 'without repetition', '')
REPLACE = ('without replacement', 'with replacement', '')
INDEPENDENT = ('independently with replacement', 'without replacement', '')
LOW = ('exactly', 'at least', '')
HIGH = ('at most', 'exactly', '')
DOMAIN = ('positive integers', 'non-negative integers', 'whole numbers')
NATURAL = ('integers', 'natural numbers (defined here as 0, 1, 2, ...)', '')
BOUND = ('excluding both endpoints', 'including both endpoints', '')
LIMIT = ('strictly less than', 'less than or equal to', 'under a limit of')
# id, level, constraint phrases, sentence, parameter settings
TEMPLATES = [
 ('books',1,ORDER,'From {n} different books, how many selections of {k} different books are possible @?',[(7,3),(9,4)]),
 ('beads',1,REPEAT,'How many ordered strings of length {k} can be made from {n} colors @?',[(5,3),(6,4)]),
 ('team',2,ORDER,'A group has {n} different people, including Ada. How many selections of {k} different people including Ada are possible @?',[(8,3),(10,4)]),
 ('scoops',1,REPEAT,'From {n} flavors, how many unordered selections of {k} scoops are possible @?',[(5,4),(7,3)]),
 ('digits',2,REPEAT,'How many length-{k} ordered codes using digits 1 through {n} start with 1, if digits are chosen @?',[(6,4),(8,3)]),
 ('red',1,REPLACE,'An urn contains {n} red balls and {k} blue balls. Two balls are drawn uniformly at random @. What is the probability that both are red?',[(5,7),(4,6)]),
 ('mix',2,INDEPENDENT,'A bag contains {n} gold and {k} silver coins. Two coins are drawn uniformly at random @. What is the probability of one of each color?',[(6,3),(3,8)]),
 ('three',2,REPLACE,'A box holds {n} black and {k} white stones. Three are drawn uniformly at random @. What is the probability exactly two are black?',[(5,4),(4,7)]),
 ('hit',2,REPLACE,'There are {n} winning and {k} losing tickets. Three are drawn uniformly at random @. What is the probability of at least one win?',[(2,6),(4,5)]),
 ('ascending',2,INDEPENDENT,'Cards are numbered 1 through {n}, one per number. Draw {k} cards uniformly at random @. What is the probability that the numbers are strictly increasing in draw order?',[(7,2),(9,3)]),
 ('heads',1,LOW,'A fair coin is tossed {n} times independently. What is the probability of @ {k} heads?',[(6,2),(8,3)]),
 ('bits',1,HIGH,'How many binary strings of length {n} contain @ {k} ones?',[(7,2),(9,3)]),
 ('committee',2,LOW,'From {n} musicians and 4 dancers (all distinct and disjoint groups), how many committees of 4 people have @ {k} musicians?',[(5,2),(6,3)]),
 ('dice',2,HIGH,'Roll {n} fair six-sided dice independently. What is the probability of obtaining @ {k} sixes?',[(4,2),(5,1)]),
 ('subsets',1,LOW,'How many subsets of a set of {n} distinct objects have size @ {k}?',[(8,4),(10,6)]),
 ('sum2',1,DOMAIN,'For x and y both drawn from the @, how many ordered pairs satisfy x + y = {n}?',[(8,0),(13,0)]),
 ('weighted',2,DOMAIN,'For x and y both drawn from the @, how many ordered pairs satisfy x + {k}y = {n}?',[(14,3),(18,4)]),
 ('sum3',2,DOMAIN,'How many ordered triples (x,y,z) of @ satisfy x + y + z = {n}?',[(8,0),(11,0)]),
 ('roots',1,NATURAL,'For x ranging over the @, how many distinct solutions are there to (x + {n})(x - {k}) = 0?',[(3,5),(7,2)]),
 ('absolute',2,NATURAL,'How many values of x among the @ satisfy |x - {k}| <= {n}?',[(6,2),(9,3)]),
 ('interval',1,BOUND,'How many integers lie between {k} and {n} @?',[(13,3),(20,4)]),
 ('square',2,LIMIT,'How many positive integers x have x squared @ {n}?',[(49,0),(121,0)]),
 ('multiples',2,BOUND,'How many multiples of 3 lie between {k} and {n} @?',[(24,6),(33,8)]),
 ('linear',2,LIMIT,'How many non-negative integers x satisfy the condition that 3x + {k} is @ {n}?',[(23,2),(31,4)]),
 ('odd',2,BOUND,'How many odd integers lie between {k} and {n} @?',[(17,5),(23,2)])
]


def text(template, n, k, phrase):
    if not phrase:
        template = template.replace('For x ranging over the @, how', 'How').replace(' among the @', '')
    if not phrase:
        template = template.replace(' @?', '?').replace(' @.', '.').replace('@ ', '')
    return template.format(n=n, k=k).replace('@', phrase)


def solve(t, n, k, b):
    """Analytic solution. b is the canonical second constraint before randomization."""
    if t == 'books':
        return (comb if b else perm)(n, k)
    if t == 'team':
        return comb(n-1, k-1) if b else k * perm(n-1, k-1)
    if t == 'scoops':
        return comb(n if b else n+k-1, k)
    if t in ('beads','digits'):
        j = int(t == 'digits')
        return perm(n-j, k-j) if b else n**(k-j)
    m = n+k
    if t == 'red':
        return F(n,m)**2 if b else F(comb(n,2),comb(m,2))
    if t == 'mix':
        return F(n*k,comb(m,2)) if b else F(2*n*k,m*m)
    if t == 'three':
        return F(3*n*n*k,m**3) if b else F(comb(n,2)*k,comb(m,3))
    if t == 'hit':
        return 1 - (F(k,m)**3 if b else F(comb(k,3),comb(m,3)))
    if t == 'ascending':
        return F(comb(n,k), perm(n,k) if b else n**k)
    if t in ('bits','dice','heads','subsets','committee'):
        js = (range(k,n+1) if b else [k]) if t in ('heads','subsets','committee') else ([k] if b else range(k+1))
        if t == 'committee':
            return sum(comb(n,j)*comb(4,4-j) for j in js if j <= 4)
        if t == 'dice':
            return F(sum(comb(n,j)*5**(n-j) for j in js),6**n)
        count = sum(comb(n,j) for j in js)
        return F(count,2**n) if t == 'heads' else count
    if t == 'sum2':
        return n+1 if b else n-1
    if t == 'sum3':
        return comb(n+2 if b else n-1,2)
    if t == 'weighted':
        return n//k+1 if b else (n-1)//k
    if t == 'roots':
        return 1 if b else 2
    if t == 'absolute':
        return n+k+1 if b else 2*n+1
    if t in ('interval','multiples','odd'):
        lo, hi = k+1-b, n-1+b
        if t == 'interval':
            return hi-lo+1
        if t == 'multiples':
            return hi//3 - (lo-1)//3
        return (hi+1)//2-lo//2
    if t == 'square':
        return isqrt(n-1+b)
    if t == 'linear':
        return (n-1+b-k)//3+1
    raise KeyError(t)


def enumerate_solution(t,n,k,b):
    """Second implementation, counting actual objects in a bounded sample space."""
    if t in ('books','team','digits','beads','scoops'):
        valid = set()
        for seq in product(range(1,n+1),repeat=k):
            if (t in ('books','team') or b) and len(set(seq)) != k:
                continue
            if (t == 'team' and 1 not in seq) or (t == 'digits' and seq[0] != 1):
                continue
            unordered = t == 'scoops' or (t in ('books','team') and b)
            valid.add(tuple(sorted(seq)) if unordered else seq)
        return len(valid)
    if t in ('red','mix','three','hit','ascending'):
        total = good = 0
        size = n if t == 'ascending' else n+k
        draws = k if t == 'ascending' else (3 if t in ('three','hit') else 2)
        with_rep = not b if t in ('ascending','mix') else b
        for seq in product(range(size),repeat=draws):
            if not with_rep and len(set(seq)) < draws:
                continue
            total += 1
            count = sum(i < n for i in seq)
            good += {'red':count==2, 'mix':count==1, 'three':count==2,
                     'hit':count>0, 'ascending':list(seq)==sorted(set(seq))}[t]
        return F(good,total)
    if t in ('bits','dice','heads','subsets','committee'):
        if t == 'committee':
            counts = [sum(i < n for i in s) for s in combinations(range(n+4),4)]
        else:
            counts = [s.count(0) for s in product(range(6 if t=='dice' else 2), repeat=n)]
        if t in ('bits','dice'):
            good = sum(i==k if b else i<=k for i in counts)
        else:
            good = sum(i>=k if b else i==k for i in counts)
        return F(good,len(counts)) if t in ('dice','heads') else good
    if t in ('sum2','sum3','weighted'):
        choices = range(0 if b else 1,n+1)
        return sum(sum(s)+(k-1)*s[1] == n if t=='weighted' else sum(s)==n
                   for s in product(choices, repeat=3 if t=='sum3' else 2))
    if t in ('roots','absolute'):
        return sum((x+n)*(x-k)==0 if t=='roots' else abs(x-k)<=n
                   for x in range(0 if b else -n-k,n+k+1))
    if t in ('interval','multiples','odd'):
        return sum((k<=x<=n if b else k<x<n) and
                   (t=='interval' or (x%3==0 if t=='multiples' else x%2==1))
                   for x in range(n+1))
    if t in ('linear','square'):
        values = (3*x+k if t=='linear' else x*x for x in range(int(t=='square'),n+1))
        return sum(v<=n if b else v<n for v in values)
    raise KeyError(t)
