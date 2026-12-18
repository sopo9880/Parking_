from io_public import *
from core import *
from registry import get_refs
from geometry import polygon
def getinputs(rows,s):
    hh=hashlib.sha256();ans=[]
    for i,r in enumerate(rows):
        if stage(r)!=s:continue
        b=pp(i).read_bytes();hh.update(hashlib.sha256(b).digest());obj=json.loads(b);assert obj['pixel']==r['pixel'];ans.append((i,r,obj['counts']))
    assert hh.hexdigest()==json.loads((OUT/'seal.json').read_bytes())['seals'][s]
    return ans
def targets(r,ref):
    w,h=r['size'];t=np.zeros((h,w),np.uint8)
    for item in ref['items']:
        p=polygon(item['segmentation'],(h,w));t[p.y:p.b,p.x:p.r] |= p.p
    return cells(t)
def run():
    rows=inventory();inputs={s:getinputs(rows,s) for s in ('dev','eval')};refs=get_refs(rows);blocks={};skips={};images=0
    for s,records in inputs.items():
        for i,r,c in records:
            ref=refs.get((r['source'],r['key']))
            if ref is None:skips[group(r)]=skips.get(group(r),0)+1;continue
            ar=areas(r['size']);roi=inside(r['size'],ref['zone']);gt=targets(r,ref)*4>=ar
            pred,known=classify(c,ar,roi);g=group(r)
            cell=blocks.setdefault(g,{}).setdefault(str(ref['block']),{});images+=1
            for key in list(pred)+list(known):
                lab=pred.get(key,pred['M']);used=roi&known.get(key,True);v=counts(gt,lab,used)
                assert v==independent(gt,lab,used)
                cell.setdefault(key,np.zeros(4,np.int64))[:] += v
            cell['images']=cell.get('images',0)+1
    clean={g:[{k:(v.tolist() if k!='images' else v) for k,v in b[z].items()} for z in sorted(b)] for g,b in sorted(blocks.items())}
    put(OUT/'counts.json',canonical(dict(blocks=clean,missing=skips,images=images)));print(images,skips)
if __name__=='__main__':run()

