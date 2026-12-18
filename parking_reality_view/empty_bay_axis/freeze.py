from eba_io import *
def main():
 rows,mp=lookup();w=load(AX/'fit.json')['par'];assert sha((AX/'fit.json').read_bytes())==load(AX/'seal.json')['fit'];assert sha(b''.join(bank(g).read_bytes() for g in EV))==load(VGT/'seal.json')['predictions']
 for g in EV:
    a=load(bank(g));p=np.array(a['p'],float).reshape(-1,2);sh=a['shape'];days=defaultdict(list)
    assert len(set(sum(a['stages'],[])))==sum(map(len,a['stages']))
    for j,t in enumerate(a['bank']):
        px=t['pixel'];assert px==a['stages'][1][j];b,x,_=inputs(mp[px],rows)
        if len(b):
            pr,_=infer(b,x,w);ctr=grid((b[:,:2]+b[:,2:])/2,sh);days[t['day']].append((ctr,pr['G']))
    data=[(date,np.concatenate([c for c,v in rec]),np.concatenate([v for c,v in rec])) for date,rec in sorted(days.items())]
    f=spatial(p,data);ls=[]
    for j,t in enumerate(a['late']):
        assert t['pixel']==a['stages'][2][j];o=options(f,t['m']);assert set(o['H'])==set(t['marks']['B']) and len(o['T'])==len(o['Q']);ls.append(dict(pixel=t['pixel'],options=o))
    put(path(g),canonical(dict(p=p.tolist(),sh=sh,field=f,late=ls,training_dates=len(data),n=sum(len(c) for _,c,x in data))));print('sealed',g,len(f),len(ls),flush=True)
 put(STORE/'seal.json',canonical(dict(predictions=seal(),code={k:sha((P/k).read_bytes()) for k in ('PROTOCOL_ko.md','axis_field.py','eba_io.py','freeze.py')})))
if __name__=='__main__':main()
