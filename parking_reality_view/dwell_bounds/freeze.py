from db_io import *
def main():
 hashes=[]
 for n in TEST:
    raw,static=data(n);seq=[]
    for c in range(raw.shape[1]):
        x=raw[:,c];s=state(x);q=[]
        for d,off in CONDS:
            t=np.arange(off,len(x),d);runs,k=propose(t,x[t],s[t]);q.append([runs,k]);
        seq.append(q)
    hashes.append(wr(S/f'cand-{n:02}.json',seq))
 wr(S/'seal.json',dict(candidates=hashes,code={q:hashlib.sha256((P/q).read_bytes()).hexdigest() for q in ('PROTOCOL_ko.md','dwell.py','db_io.py','freeze.py')}));print('sealed 12 sequences before comparison')
if __name__=='__main__':main()

