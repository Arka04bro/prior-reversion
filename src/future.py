"""Inactive follow-up helpers. These do not call a model."""
from .utils.seeds import seed


def reversals(prefs_left,prefs_right):
    return sorted(k for k in prefs_left.keys() & prefs_right.keys()
                  if {prefs_left[k]['preferred'],prefs_right[k]['preferred']}=={'A','B'})


def prime_arm(pair_id,rollout,master):
    return ['neutral','A','B'][seed(master,'prime',pair_id,rollout)%3]


def recall_turn():
    return {'role':'user','content':'Restate the given mathematical constraints exactly, without solving the problem again.'}
