from rg_io import *
from collections import defaultdict,Counter
from scipy import ndimage as ndi
def main():
 r=json.loads((O/'results.json').read_bytes());d=defaultdict(Counter);n=0;pixel=0;means=defaultdict(lambda:defaultdict(list));names=files('testannot');seq=defaultdict(list)
 for f in names:
  a=np.asarray(Image.open(MASK/f.name));g=np.asarray(Image.open(f));k=f.name.partition('_')[0];seq[k].append(f.name);h,w=g.shape;rd=a==6;vv=(a==20)|(a==80)|(a==83)|(a==102);s0=np.zeros_like(rd);s0[int(.90*h):98*h//100,35*w//100:65*w//100]=rd[int(.90*h):98*h//100,35*w//100:65*w//100];vvv=[np.zeros_like(rd),vv,np.flip(vv,axis=1)];m={'R':rd};n+=g.size
  for name,x in zip('SBI',vvv):
   m[name]=ndi.binary_propagation(s0,structure=np.ones((3,3)),mask=rd|x)&rd
  patch=m['B']&~m['S'];hc=np.bincount(g[patch],minlength=12);pixel+=int(patch.sum());mgs={}
  for name,x in m.items():
   y=g!=11;hit=np.count_nonzero((g[x&y])==3);fp=np.count_nonzero(x&y)-hit;fn=np.count_nonzero(g==3)-hit;total=hit+int(fp)+int(fn);mgs[name]=hit/total if total else None
   for kk in ('all',k):
    cnt=d[kk];cnt[name+'_tp']+=hit;cnt[name+'_fp']+=int(fp);cnt[name+'_fn']+=int(fn)
    if total:means[kk][name].append(hit/total)
  for kk in ('all',k):
   cnt=d[kk];cnt['images']+=1;cnt['pixels']+=g.size;cnt['valid']+=np.count_nonzero(g!=11);cnt['R_true_missed_by_S']+=np.count_nonzero((g==3)&rd&~m['S']);cnt['seed_empty']+=int(not np.any(s0))
   for j,x in enumerate(hc):cnt['added_gt_'+str(j)]+=int(x)
   if mgs['B'] is None or mgs['S'] is None:cnt['undefined_pairs']+=1
   else:cnt['better' if mgs['B']>mgs['S'] else 'worse' if mgs['B']<mgs['S'] else 'same']+=1
 for k,v in d.items():
  assert v==Counter(r['counts'][k]),(k,v-Counter(r['counts'][k]))
  for a,b in means[k].items():assert abs(np.mean(b)-r['metrics'][k][a]['image_mean_iou'])<1e-12
 # Separate deterministic model replay, no labels influence input selection.
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 import torch
 from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
 proc=SegformerImageProcessor.from_pretrained(str(MODEL),local_files_only=True);model=SegformerForSemanticSegmentation.from_pretrained(str(MODEL),local_files_only=True).to('cuda').eval();samples=0
 with torch.inference_mode():
  for names in seq.values():
   names=sorted(names)
   for f in [names[0],names[len(names)//2],names[-1]]:
    img=Image.open(DATA/'CamVid/test'/f).convert('RGB');lo=model(**proc(images=img,return_tensors='pt').to('cuda')).logits;out=torch.nn.functional.interpolate(lo,(img.height,img.width),mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy();assert np.array_equal(out,np.array(Image.open(MASK/f)));samples+=1
 out=dict(mismatches=0,images=len(files('testannot')),reference_pixels=n,additional_pixels_checked=pixel,replayed_images=samples,segmentations_checked=4*len(files('testannot')));dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

