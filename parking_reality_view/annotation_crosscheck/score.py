import sys,json,numpy as np
from collections import Counter
from common import C,O,R,h,dump,previous
from compare import region,original,compare
sys.path.insert(0,str(R/'bay_anchor'));from anchor_data import data_for
def main():
    plan=json.loads((C/'plan.json').read_bytes());assert h((C/'plan.json').read_bytes())=='d0c42e26abb71b4609f784cb51d2ff3fdacf4950544a72cdf032fb2b5f0b0d85'
    rec=json.loads((C/'receipt.json').read_bytes());out={};prior=previous()
    for g,ids in plan.items():
        z=prior[g];rows={r['uid']:r for r in z['rows']};bb=np.asarray(z['anchors']);anc=(bb[:,:2]+bb[:,2:])*[640,360]
        labs,s=data_for(g,[(None,None,str(u),1) for u in ids],'spots');q=Counter(selected=len(ids));days=set();frames=[]
        for u in ids:
            v=rec[f'{g}:{u}'];q['file_pairs']+=len(v['pair'])==2;q['identical_bytes']+=v['same_bytes'];q['identical_pixels']+=v['same_pixels']
            if not v['same_pixels'] or str(u) not in labs:continue
            row=rows[u];days.add(tuple(row['day']));raw=(C/f"{g}-{v['index']}.xml").read_bytes()
            assert h(raw)==v['pair']['xml'];orig=original(raw)
            zone,ann=labs[str(u)];revised=[r for a in ann if (r:=region(a['segmentation'][0],int(a['category_id']))) is not None]
            c=compare(anc,row['V'],orig,revised,zone);frames.append(dict(c));q.update(c);q['scored']+=1
        q['dates']=len(days);out[g]=dict(total=q,frames=frames)
    s=[k['total'] for k in out.values()];u=out['ufpr04']['total']
    crit=[all(v['scored']>=20 for v in s),all(v['dates']>=8 for v in s),u['recovered_original']>=50,u['revised_unmatched']>0 and u['recovered_vacant']>=.3*u['revised_unmatched'],all(v['state_agree']+v['state_disagree']>0 and v['state_agree']>=.95*(v['state_agree']+v['state_disagree']) for v in s)]
    r=dict(sites=out,criteria=crit,selection_sha=h((C/'plan.json').read_bytes()),receipt_sha=h((C/'receipt.json').read_bytes()));dump(O/'results.json',r);print({g:v['total'] for g,v in out.items()},crit)
if __name__=='__main__':main()
