import hashlib
import json


def seed(master, *parts):
    key = json.dumps([master, *parts], separators=(',', ':')).encode()
    # Disjoint random streams for independent experimental arms.
    arm = ('neutral', 'natural', 'forced', 'sampled', 'fresh', 'check', 'speed')
    tag = arm.index(parts[0]) + 1 if parts and parts[0] in arm else 0
    return tag * 2**28 + int(hashlib.sha256(key).hexdigest()[:7], 16)
