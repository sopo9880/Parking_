from te_io import *
from events import *
def run():
 cv2.setNumThreads(1);rows,gp,_,_=split();old=json.loads((prev.STORE/'seal.json').read_bytes());checks={}
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for c,rs in gp.items():
        sig=[]
        for z,(i,j) in enumerate(rs):
            p=prev.STORE/c/(str(z)+'.json');assert sha(p.read_bytes())==old['packets'][c][z];v=json.loads(p.read_bytes());w,h=v['wh'];x,y=v['frames'];assert (x['pixel'],y['pixel'])==(rows[i]['pixel'],rows[j]['pixel']);a,b=[prep_boxes(k['obs']['P'],w,h,[0,0,w,h])[0] for k in (x,y)];im,=fetch(f,rows[i]);jm,=fetch(f,rows[j]);out,n,drop=proposals(a,b,im,jm,33101+int(c[3:])*183+z);d=dict(pixel=[x['pixel'],y['pixel']],wh=[w,h],all_boxes=[a.tolist(),b.tolist()],proposals={k:[np.asarray(v).tolist() for v in q] for k,q in out.items()},links=n,veto=drop);path=STORE/c/(str(z)+'.json');put(path,canonical(d));sig.append(sha(path.read_bytes()));
        checks[c]=sig;print('sealed',c,len(rs),flush=True)
 put(STORE/'seal.json',canonical(dict(packets=checks,code={n:sha((P/n).read_bytes()) for n in ('events.py','observe.py','te_io.py','PROTOCOL_ko.md')})))
if __name__=='__main__':run()

