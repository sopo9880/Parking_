import json
from collections import Counter
MODES='H0 H1 F0 F1'.split()
def tally(full):
    sites={}
    for g,rows in full.items():
        s={}
        for arm in ('C','P'):
            s[arm]={}
            for mode in MODES:
                cn=Counter()
                for row in rows:
                    v=row[arm][mode];base=row[arm]['H0']['clear'];cn.update(dict(n=1,detected=int(v['H']),v_clear=int(v['V']),clear=int(v['clear']),restored=int(not base and v['clear']),lost=int(base and not v['clear']),area=v['area'],ring=v['ring'],ring_abs=v['ring_abs'],all_abs=v['all_abs']))
                s[arm][mode]=dict(cn)
        sites[g]=s
    def attr(arm,md,k):return sum(s[arm][md][k] for s in sites.values())
    def reject(arm,md):return attr(arm,md,'n')-attr(arm,md,'clear')
    baseline=reject('P','H0');f=reject('P','F1');criteria=[sum(s['C']['H0']['n']+s['P']['H0']['n'] for s in sites.values())==62 and baseline==14 and reject('C','H0')==31,f<=7,all(s['P']['F1']['clear']-s['P']['H0']['clear']>=2 for s in sites.values()),reject('C','F1')>=29,attr('P','F1','ring_abs')<=.60*attr('P','H0','ring_abs'),f+2<=min(reject('P','F0'),reject('P','H1'))]
    return dict(sites=sites,criteria=criteria)
if __name__=='__main__':
    from run import O,C,dump,sha
    f=C/'records.json';q=tally(json.loads(f.read_bytes()));q['seal']=sha(f.read_bytes());dump(O/'results.json',q);print('criteria',q['criteria']);print({g:{a:{m:(v['detected'],v['clear'],v['restored'],v['lost'],v['ring_abs']/3/v['ring']) for m,v in av.items()} for a,av in gg.items()} for g,gg in q['sites'].items()})

