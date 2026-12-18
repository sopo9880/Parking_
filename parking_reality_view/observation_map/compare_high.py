"""Exploratory post-primary comparison against strongest single arm at matched review budget."""
from score import *
def run():
    rows=inventory();rec=getinputs(rows,'eval');refs=get_refs(rows);out={}
    for i,r,c in rec:
        ref=refs.get((r['source'],r['key']))
        if ref is None:continue
        size=r['size'];ar=areas(size);roi=inside(size,ref['zone']);gt=targets(r,ref)*4>=ar;p,k=classify(c,ar,roi)
        ids=np.flatnonzero(roi);margin=np.abs(4*np.array(c[3])-ar)/ar;order=ids[np.lexsort((ids,margin[ids]))];mask=roi.copy();mask[order[:sum(roi&~k['D'])]]=False
        b=independent(gt,p['H'],mask);bc=counts(gt,p['H'],mask);assert b==bc
        d=counts(gt,p['M'],roi&k['D']);assert d[0]==b[0]
        key='CNR' if group(r).startswith('cam') else 'NDIS'
        v=out.setdefault(key,dict(frames=0,cells=0,h_errors=0,d_errors=0));v['frames']+=1;v['cells']+=b[0];v['h_errors']+=b[1]+b[2]-2*b[3];v['d_errors']+=d[1]+d[2]-2*d[3]
    put(OUT/'exploratory.json',canonical(out));print(out)
if __name__=='__main__':run()

