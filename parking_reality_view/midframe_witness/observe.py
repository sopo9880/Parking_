from io_study import *
from witness import choose
def main():
    rows,gp,tails=split();checks={}
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
        for g,blocks in gp.items():
            a=[]
            for block in blocks:
                ims=[next(fetch(f,rows[i])) for i in block];assert len({im.shape for im in ims})==1
                a.append(dict(pixel=[rows[i]['pixel'] for i in block],wh=list(ims[0].shape[1::-1]),k=choose(ims)))
            file=STORE/(g+'.json');put(file,canonical(a));checks[g]=sha(file.read_bytes());print(g,len(a),flush=True)
    put(STORE/'seal.json',canonical(dict(packets=checks,code={n:sha((P/n).read_bytes()) for n in ('witness.py','io_study.py','observe.py','PROTOCOL_ko.md')})))
if __name__=='__main__':main()

