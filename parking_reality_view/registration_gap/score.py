from pathlib import Path
import json,os,hashlib,collections
from rg_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/registration-gap';S=Path(os.environ['LOCALAPPDATA'])/'ParkingRegistrationGap20261218'
def main():
 seal=json.loads((S/'seal.json').read_bytes());st={k:{m:{n:0 for n in ['n',*'OSIA','addAI','loseIA','addSO','loseOS','large']} for m in ['pos','neg']} for k in ('setup','later','shift')};d=dict(counts=st,code=seal['code'],synthetic_ok=0,new=0,newlarge=0,checks=0)
 for i,h in enumerate(seal['raw']):
    b=(S/f'bank{i}.json').read_bytes();assert hashlib.sha256(b).hexdigest()==h;rows=json.loads(b)
    for stage,y,r in rows:
        v=st[stage]['pos' if y else 'neg'];o,s,j,a,l,err=r;v['n']+=1
        for k,b in zip('OSIA',r):v[k]+=b
        v['addAI']+=a and not j;v['loseIA']+=j and not a;v['addSO']+=s and not o;v['loseOS']+=o and not s;v['large']+=l;assert not l or a
        if stage!='shift' and y and a and not j:d['new']+=1;d['newlarge']+=l
        if stage=='shift':d['synthetic_ok']+=err is not None and err<=4
        d['checks']+=1
 for ss in st.values():
    for v in ss.values():assert v['addAI']-v['loseIA']==v['A']-v['I'] and v['addSO']-v['loseOS']==v['S']-v['O']
 for n,z in [('measurements',d),('summary',calc(d))]:(O/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n','utf8',newline='\n');
 print(st,calc(d),d['new'],d['newlarge'],d['synthetic_ok'])
if __name__=='__main__':main()

