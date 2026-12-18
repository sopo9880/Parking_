"""Decode selected label records only. The parent VM01 loader enforces a whole-inventory missing-label count."""
from pathlib import Path
import json,zipfile
from registry import meta_paths,meta_doc,NDIS,NDIS_DIGEST,fixed

def get_refs(rows):
 wanted={(r['source'],r['key']):r for r in rows};out={}
 def take(doc,src,tag):
  ids={}
  for im in doc['images']:
   if src=='cnr':
    day,hh,mm,ss=Path(im['file_name']).stem.split('_');assert int(ss)==0;key=f'{tag}/{day}/{int(hh)*60+int(mm)}'
   elif src=='pk_camera':key=str(im['id'])
   else:key=tag+'/imgs/'+im['file_name']
   k=src,key
   if k not in wanted:continue
   assert k not in out and wanted[k]['size']==[im['width'],im['height']];out[k]=dict(items=[],zone=im.get('annotationsRectangle'));ids[im['id']]=k
  for a in doc['annotations']:
   if a['image_id']in ids:
    assert not a.get('iscrowd');out[ids[a['image_id']]]['items'].append(a)
 for i,p in enumerate(meta_paths(),1):
  src='cnr'if i<10 else 'pk_camera'
  if any(s==src and (src!='cnr'or k.startswith(str(i)+'/'))for s,k in wanted):take(meta_doc(p),src,i)
 if any(s=='ndis'for s,k in wanted):
  with zipfile.ZipFile(fixed(NDIS,NDIS_DIGEST))as z:
   for tag,fn in [('train','train/train_coco_annotations.json'),('validation','validation/val_coco_annotations.json')]:
    if any(s=='ndis'and k.startswith(tag+'/')for s,k in wanted):take(json.loads(z.read(fn)),'ndis',tag)
 assert set(out)<=set(wanted);return out
