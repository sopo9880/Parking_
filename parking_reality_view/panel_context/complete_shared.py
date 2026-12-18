"""Complete previously empty shared-hit columns on unpublished aggregates; nothing else changes."""
from px_io import *
from px_stats import calc
def main():
 a=OUT/'measurements.json';b=OUT/'summary.json';d=json.loads(a.read_bytes());q=json.loads(b.read_bytes())
 assert q==calc(d)
 for name,path in [('initial-aggregate',a),('initial-summary',b)]:put(ST/(name+'.json'),path.read_bytes())
 for v in d['data'].values():
    c=v['ctx'];n=v['m']['M']['hits50']-c['onlyM'];m=v['m']['A']['hits50']-c['onlyA'];assert n==m and (c['sameM'],c['sameA']) in ((0,0),(n,m));c['sameM']=n;c['sameA']=m
 new=calc(d);assert q['criteria']==new['criteria'] and all(q['by'][k]['m']==v['m'] and q['by'][k]['stability']==v['stability'] and q['by'][k]['flip']==v['flip'] for k,v in new['by'].items());a.write_bytes(canonical(d));b.write_bytes(canonical(new))
if __name__=='__main__':main()

