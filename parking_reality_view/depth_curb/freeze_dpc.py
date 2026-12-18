from dp_io import *
def load():
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 assert sha(DEPTH/'model.safetensors')=='3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70' and sha(MODEL/'pytorch_model.bin')=='187ca07bea003a5717c63d04ea90b07f33cd033c0ebf44b4b89fce5070d6c8f3'
 import torch
 from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation,AutoImageProcessor,AutoModelForDepthEstimation
 sp=SegformerImageProcessor.from_pretrained(str(MODEL),local_files_only=True);sm=SegformerForSemanticSegmentation.from_pretrained(str(MODEL),local_files_only=True).to('cuda').eval();dp=AutoImageProcessor.from_pretrained(str(DEPTH),local_files_only=True)
 dm,info=AutoModelForDepthEstimation.from_pretrained(str(DEPTH),local_files_only=True,output_loading_info=True);assert not info['missing_keys'] and not info['mismatched_keys'] and not info['unexpected_keys'],info;dm=dm.to('cuda').eval()
 @torch.inference_mode()
 def infer(img):
  im=img.convert('RGB');hw=(im.height,im.width);s=sm(**sp(images=im,return_tensors='pt').to('cuda')).logits;s=torch.nn.functional.interpolate(s,hw,mode='bilinear',align_corners=False)[0];v,i=s.topk(2,dim=0);dd=dm(**dp(images=im,return_tensors='pt').to('cuda')).predicted_depth;z=torch.nn.functional.interpolate(dd.unsqueeze(1),hw,mode='bilinear',align_corners=False)[0,0]
  return dict(first=i[0].to(torch.uint8).cpu().numpy(),second=i[1].to(torch.uint8).cpu().numpy(),margin=(v[0]-v[1]).cpu().numpy(),depth=z.cpu().numpy())
 return infer
def main():
 MASK.mkdir(exist_ok=True,parents=True);infer=load();man={};n=0
 for j,p in enumerate(inputs('val')):
  f=MASK/(p.stem+'.npz')
  if not f.exists():
   x=infer(Image.open(p));assert np.all(np.isfinite(x['depth'])) and np.all(x['margin']>=0);np.savez_compressed(f,**x);n+=1
  man[f.name]=sha(f)
  if j%25==0:print('sealed',j+1,flush=True)
 dump(D/'sealed.json',man);(D/'seal.txt').write_text(sha(D/'sealed.json'),encoding='ascii');print('new_pairs',n,sha(D/'sealed.json'))
if __name__=='__main__':main()

