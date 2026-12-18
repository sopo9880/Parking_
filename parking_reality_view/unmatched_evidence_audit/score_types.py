from pathlib import Path
import sys,json,math,hashlib
from collections import Counter
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'unmatched-evidence-audit';sys.path.insert(0,str(ROOT/'error_review_replication'));import err_common as old
from err_common import sha,canonical,put,subset,LAB
from registry import get_refs
from geometry import boxes_xyxy,allowed,bb,match,polygon,np
from uea_math import maxcard,wrap,calc
from scipy.optimize import linear_sum_assignment
def types(b,g,ann,zone,size):
 mat=bb(b,g);m=match(mat,.5);used=set(m.values());u=[i for i in range(len(b))if i not in m];free=[j for j in range(len(g))if j not in used];kind={i:'correct'for i in m};cent=(b[:,:2]+b[:,2:])/2;gc=(g[:,:2]+g[:,2:])/2
 loc=Counter({k:0 for k in ('center','sham','unique_L','coarse','queries','candidate_edges','L_crosschecks')});w,h=size;l=zone[0] if zone else 0;sw=zone[2] if zone else w;cache={}
 def test(j,x,y):
    col,row=math.floor(x),math.floor(y)
    if col<g[j,0]-1 or row<g[j,1]-1 or col>g[j,2]+1 or row>g[j,3]+1:return False
    if j not in cache:cache[j]=polygon(ann[j]['segmentation'],(h,w))
    s=cache[j];r1,c1=row-s.y,col-s.x
    if not(0<=r1<s.h and 0<=c1<s.w):return False
    a=bool(s.p[r1,c1]);vals=np.flatnonzero(s.p[r1]);ix=np.searchsorted(vals,c1);assert a==bool(ix<len(vals) and vals[ix]==c1);loc['queries']+=1;return a
 inside={}
 for i in u:
    x,y=cent[i];inside[i]=set(j for j in range(len(g))if test(j,x,y));xm=wrap(x,l,sw);loc['center']+=int(bool(inside[i]));loc['sham']+=int(any(test(j,xm,y) for j in range(len(g))))
    if any(mat[i,j]>=.5 for j in used):kind[i]='D'
 rem=[i for i in u if i not in kind];score=np.zeros((len(rem),len(free)));edges=[]
 for a,i in enumerate(rem):
    e=[]
    for c,j in enumerate(free):
       if j in inside[i] and mat[i,j]>=.10 and b[i,0]<=gc[j,0]<=b[i,2] and b[i,1]<=gc[j,1]<=b[i,3]:score[a,c]=mat[i,j];e.append(c)
    edges.append(e)
 hmatch=match(score,.10);assert len(hmatch)==maxcard(edges);loc['L_crosschecks']=1;loc['candidate_edges']=sum(map(len,edges))
 for a,c in hmatch.items():
    kind[rem[a]]='L';loc['unique_L']+=int(len(edges[a])==1 and sum(c in e for e in edges)==1)
 for i in rem:
    if i not in kind:kind[i]='S' if inside[i] else 'N'
 loc['coarse']=len(match(mat[np.ix_(u,free)],.25));assert len(kind)==len(b) and len(m)==list(kind.values()).count('correct')
 return [kind[i]for i in range(len(b))],loc
def main():
 s=json.loads((old.S/'seal.json').read_bytes());assert (old.O/'seal.json').read_bytes()==(old.S/'seal.json').read_bytes();assert s['code']==old.code() and s['gpu']==sha((old.S/'gpu.json').read_bytes())
 bl=json.loads((old.S/'blind.json').read_bytes());gpu=json.loads((old.S/'gpu.json').read_bytes());assert s['sha']==sha(canonical(bl));rr,grp=subset();refs=get_refs(rr);tab={};prior=json.loads((old.O/'measurements.json').read_bytes())
 for k,ids in grp.items():
    ku='frames pred gt budget center sham unique_L coarse queries candidate_edges L_crosschecks correct D L S N'.split()+[a+c for a in 'FT' for c in ('correct','D','L','S','N')]
    t=tab[k]=Counter({key:0 for key in ku});targets=[];ss={a:[]for a in 'FT'}
    for i in ids:
       r=rr[i];ref=refs.get((r['source'],r['key']))
       if ref is None:continue
       p=(old.S/'public'/f'{i}.json').read_bytes();sv=(old.S/'blind'/f'{i}.json').read_bytes();assert sha(p)==gpu['records'][str(i)] and sha(sv)==bl[str(i)];z=json.loads(p);assert z['px']==r['pixel']
       b=np.array(z['box']).reshape(-1,4);gi=boxes_xyxy(ref['items']);zone=ref['zone'];ok=np.where(allowed(b,zone,False))[0];gq=np.where(allowed(gi,zone,False))[0];g=gi[gq];v,loc=types(b[ok],g,[ref['items'][j]for j in gq],zone,r['size']);targets+=v;t.update(v);t.update(loc);t.update(frames=1,pred=len(ok),gt=len(g))
       for a,vv in ss.items():vv.extend(json.loads(sv)[a][int(j)] for j in ok)
    t['budget']=math.ceil(.1*len(targets))
    for a,v in ss.items():
       picked=sorted(range(len(v)),key=lambda j:(-v[j],j))[:t['budget']];t.update(a+targets[j] for j in picked);w=prior['groups'][k][a];assert len(v)==w['n'] and t['budget']==w['budget'] and t['budget']-t[a+'correct']==w['hits']
    assert t['pred']-t['correct']==prior['groups'][k]['F']['errors']
 d=dict(groups=tab,code={n:sha((P/n).read_bytes())for n in ['uea_math.py','score_types.py']},frozen=sha((old.O/'seal.json').read_bytes()));q=calc(tab);put(O/'measurements.json',canonical(d));put(O/'summary.json',canonical(q));print(q,{k:(v['D'],v['L'],v['S'],v['N'],v['FN'],v['TN'])for k,v in tab.items()})
if __name__=='__main__':main()
