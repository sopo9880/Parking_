from ep_io import *
from pavement import *
from parking_infer import observe
def main():
 D.mkdir(exist_ok=True);src,ix=source();infer=model();new=0;start=0;manifest={};results={}
 for name in vb.SETS:
  z=src[name];anchors=np.asarray(z['anchors']);images=image_list(name);dates=[tuple(x['date']) for x in ix[start:start+256]];dev=set(sorted(set(dates))[:15]);values=[];mirror=[];seen=[];tr=[];days=[];checks=[]
  for j,im in enumerate(images):
   g=start+j;exp=ix[g];assert exp['key']==im['id'] and exp['source']==name;f=D/f'{g:03d}.png'
   if not f.exists():
    a,b,pic=vb.read(im);assert (a,b)==(exp['sha'],exp['pixel']);Image.fromarray(infer(pic)).save(f);new+=1
   manifest[str(g)]=sha(f);v,m=scores(np.asarray(Image.open(f)),anchors);values.append(v);mirror.append(m)
   if dates[j] in dev:
    q=vb.OUT/'records'/f'{g:04d}.json';rec=json.loads(q.read_bytes());assert rec['index']==g and rec['pixel']==exp['pixel'];hh=np.zeros(len(anchors),bool);bb=np.asarray(rec['result']['boxes']).reshape(-1,4)/[1280,720,1280,720]
    for k,_ in observe(bb,anchors):hh[k]=True
    tr.append(j);seen.append(hh);days.append(str(dates[j]))
   if j%64==0:print(name,j,flush=True)
  b,el=background(np.asarray(values)[tr],seen,days);rows=[]
  for row in z['rows']:
   j=row['index']-start;assert dates[j] not in dev;pool=row['B'];n=len(row['V']);rows.append(dict(index=row['index'],F=ranking(n,pool,values[j]),J=ranking(n,pool,values[j]-b),M=ranking(n,pool,mirror[j])))
  results[name]=dict(rows=rows,eligible=el,fallback=len(anchors)-el);start+=len(images)
 out=dict(masks=manifest,sites=results);dump(D/'frozen.json',out);(D/'seal.txt').write_text(sha(D/'frozen.json'),encoding='ascii');print('SEALED',sha(D/'frozen.json'),len(manifest),'new',new)
if __name__=='__main__':main()

