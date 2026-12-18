from rg_io import *
from time import perf_counter
def main():
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');MASK.mkdir(exist_ok=True);assert sha(MODEL/'pytorch_model.bin')=='187ca07bea003a5717c63d04ea90b07f33cd033c0ebf44b4b89fce5070d6c8f3'
 import torch
 from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation
 assert torch.cuda.is_available();processor=SegformerImageProcessor.from_pretrained(str(MODEL),local_files_only=True);model=SegformerForSemanticSegmentation.from_pretrained(str(MODEL),local_files_only=True).to('cuda').eval();assert model.config.id2label[6]=='road' and model.config.id2label[20]=='car';used=[];manifest={}
 with torch.inference_mode():
  for j,f in enumerate(files('test')):
   path=MASK/f.name
   if not path.exists():
    im=Image.open(f).convert('RGB');v=processor(images=im,return_tensors='pt').to('cuda');t=perf_counter();lo=model(**v).logits;native=torch.nn.functional.interpolate(lo,size=(im.height,im.width),mode='bilinear',align_corners=False)[0].argmax(0).to(torch.uint8).cpu().numpy();used.append(perf_counter()-t);assert native.shape==(im.height,im.width);Image.fromarray(native).save(path)
   manifest[f.name]=sha(path)
   if j%60==0:print('frozen',j+1,flush=True)
 dump(D/'seal.json',manifest);(D/'seal.txt').write_text(sha(D/'seal.json'),encoding='ascii');print('sealed',len(manifest),'new',len(used),sha(D/'seal.json'))
if __name__=='__main__':main()

