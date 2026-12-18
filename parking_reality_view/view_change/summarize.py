from pathlib import Path
import json,random
OUT=Path(__file__).resolve().parents[1]/'reports'/'view-change';M='OSGB';POS=('fixed','shift','rotate','foreground');NEG=('mosaic','flat')
def agg(groups,ks,arm,kinds):
 lst=[groups[k][t][arm] for k in ks for t in kinds if t in groups[k]];return [sum(v[i] for v in lst) for i in range(6)]
def summary(obj):
 g=obj['groups'];result={}
 for nm,ks in [('dev',['cam1']),('CNR',[k for k in g if k.startswith('cam') and k!='cam1']),('NDIS',['day','night'])]:
    result[nm]={}
    for key in M:
        sets={t:agg(g,ks,key,[t]) for t in [*POS,*NEG,'native_plus']};sets['positive']=agg(g,ks,key,POS);sets['invalid']=agg(g,ks,key,NEG);result[nm][key]=sets
 sets=[result[n] for n in ('CNR','NDIS')]
 p=[z['B']['positive'] for z in sets];invalid=[z['B']['invalid'] for z in sets];si=sum(z['S']['invalid'][1] for z in sets);bi=sum(x[1] for x in invalid);nat=result['CNR']['B']['native_plus']
 fg=[sum(z[k]['foreground'][2] for z in sets) for k in ('S','B')];nf=sum(z['B']['foreground'][0] for z in sets)
 gates=[all(v[2]>=.97*v[0] for v in p),bi==0,all(v[3]==0 for v in p),si>0 and bi<=.5*si,fg[1]-fg[0]>=.02*nf,nat[2]>=.90*nat[0]]
 result['gates']=gates;return result
if __name__=='__main__':
 v=summary(json.loads((OUT/'counts.json').read_bytes()));(OUT/'summary.json').write_text(json.dumps(v,indent=1,sort_keys=True)+'\n','utf8')
 for n in ('CNR','NDIS','dev'):
    for m in M:
        z=v[n][m];print(n,m,'p',z['positive'],'neg',z['invalid'],'fg',z['foreground'],'nat',z['native_plus'])
 print(v['gates'])

