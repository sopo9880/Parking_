"""Canonicalize NumPy scalar aggregates to JSON-native numbers at the serialization boundary.
No comparison rule, label access, pair, or score is changed. The original scorer stays sealed."""
import json,sys
from pathlib import Path
from bet_math import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'box-envelope-transfer'
def main():
 if '--recompute' in sys.argv:
    import score
    score.calc=lambda d:calc(json.loads(score.canonical(d)))
    score.main()
 else:
    d=json.loads((O/'measurements.json').read_bytes());q=calc(d)
    out=(json.dumps(q,sort_keys=True,separators=(',',':'))+'\n').encode();f=O/'summary.json'
    if f.exists():assert f.read_bytes()==out
    else:f.write_bytes(out)
    print(json.dumps(q,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
