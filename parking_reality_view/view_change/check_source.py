from bench import *
from fingerprints import add
def run():
 hs={'H':hashlib.sha256()}
 for i,r in enumerate(inventory()):
    obj=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert obj['pixel']==r['pixel'];add(hs,obj['out'],bytes.fromhex(r['pixel']))
 x=hs['H'].hexdigest();assert x==json.loads((ROOT/'reports'/'vehicle-masks'/'public-fingerprints.json').read_bytes())['methods']['H']
 put(OUT/'input-mask-digest.json',canonical(dict(public_frames=1818,H=x)));print(x)
if __name__=='__main__':run()

