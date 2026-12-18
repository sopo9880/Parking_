from context_io import *
from eval_pairs import assignments
def indicators(before,after):
    return {'both':1,'initial_clear':int(before=='clear'),'end_occupied':int(after=='occupied'),'clear_to_occupied':int(before=='clear' and after=='occupied'),'clear_to_withhold':int(before=='clear' and after=='withhold'),'clear_to_clear':int(before==after=='clear')}
def tally(case,anchor,states):
    cn=Counter(n=1)
    if anchor is None:cn['missing_anchor']=1;return cn,'missing'
    i=anchor;first,last=states[0]['states'][i],states[1]['states'][i];cn.update(indicators(first,last));cn[first+'__'+last]+=1
    return cn,first+'__'+last
def criteria(n,d,e,k):
    per=lambda x,q:e[x]>=q*n if n else False
    return [n>=24 and d>=6,per('both',.80),per('initial_clear',.70),per('end_occupied',.70),per('clear_to_occupied',.50),k['n']>0 and k['clear_to_occupied']<=.05*k['n']]
def main():
    F,_=inputs();co=json.loads((C/'cohort.json').read_bytes());pred=json.loads((C/'blind.json').read_bytes());receipt=json.loads((C/'receipt.json').read_bytes());assert sha((C/'source.json').read_bytes())==pred['source']
    out={};cs=[]
    for g,rows in co.items():
        keys=[(None,0,str(k),1) for r in rows for k in r['id']];ref,h=data_for(g,keys,'spots');B=np.array(F[g]['anchors'])*[1280,720,1280,720];cnt={s:Counter() for s in ('event','control')};cross=Counter()
        for row,state in zip(rows,pred['sites'][g],strict=True):
            maps=[];links=[]
            for k in row['id']:
                mapped=assignments(B,ref[str(k)]);maps.append({canonical(poly):i for i,(cat,poly) in mapped.items()});links.append(classes(ref[str(k)]))
            categories={}
            for cat,expected in [('event',1),('control',0)]:
                if row[cat] is None:continue
                geom=canonical(row[cat]);assert [a[geom] for a in links]==[0,expected];start,end=[m.get(geom) for m in maps]
                valid=start if start is not None and start==end else None
                counts,what=tally(cat,valid,state);cnt[cat].update(counts);categories[cat]=what
            if 'control' in categories:cross[(categories['event'],categories['control'])]+=1
        crit=criteria(len(rows),receipt[g]['dates'],cnt['event'],cnt['control']);cs.append(crit);out[g]=dict(census=receipt[g],event=cnt['event'],control=cnt['control'],paired=[list(k)+[v] for k,v in sorted(cross.items())],criteria=crit,spot_sha=h)
    res=dict(sites=out,criteria=[all(x) for x in zip(*cs)],cohort=sha((C/'cohort.json').read_bytes()),source=pred['source'],blind=sha((C/'blind.json').read_bytes()));dump(O/'results.json',res);print({g:(r['event'],r['control'],r['criteria']) for g,r in out.items()},res['criteria'])
if __name__=='__main__':main()

