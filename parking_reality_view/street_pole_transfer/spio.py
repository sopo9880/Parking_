from pathlib import Path
import os,sys,json,time
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'road_connectivity'),str(R/'depth_curb')];import dp_io as dp;import rg_io as rg
import numpy as np
from PIL import Image
D=Path(os.environ['LOCALAPPDATA'])/'ParkingStreetPoleSPT01';W=D/'model';O=R/'reports/street-pole-transfer';sha=rg.sha;dump=rg.dump
NAME='nvidia/segformer-b0-finetuned-cityscapes-1024-1024';REV='21b3847fae21ddee674abd31129307b6a1235bd9';MODEL_SHA='027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c'
def imgs(section,label=False):return (rg.files('testannot' if label else 'test') if section=='test' else dp.inputs('valannot' if label else 'val'))
def ade(which,filename,manifest):
 if which=='test':
  q=rg.MASK/filename;assert sha(q)==manifest[filename];return np.asarray(Image.open(q))
 q=dp.MASK/(Path(filename).stem+'.npz');assert sha(q)==manifest[filename] if filename in manifest else sha(q)==manifest[q.name];return np.load(q)['first']
def source_man(which):
 f=(rg.D/'seal.json' if which=='test' else dp.D/'sealed.json');assert sha(f)=={'test':'cd269e21c451865a7068713105bdcdbf97afef977acc4e82d801b65de967853d','val':'671d1620fadf1bf2fadbc1076dcef9b049258c9bd9669ea8a70c66ea2cd8e3dc'}[which];return json.loads(f.read_bytes())
def net():
 import torch
 from transformers import SegformerImageProcessor,SegformerForSemanticSegmentation,SegformerConfig
 assert sha(W/'pytorch_model.bin')==MODEL_SHA;os.environ['HF_HUB_OFFLINE']='1';sp=SegformerImageProcessor.from_pretrained(str(W),local_files_only=True);cfg=SegformerConfig.from_pretrained(str(W),local_files_only=True);assert cfg.id2label[5]=='pole';m=SegformerForSemanticSegmentation(cfg);m.load_state_dict(torch.load(W/'pytorch_model.bin',map_location='cpu',weights_only=True),strict=True);m.eval().cuda()
 @torch.inference_mode()
 def forward(pic,n):
  torch.cuda.synchronize();t=time.perf_counter();v=sp(images=pic.convert('RGB'),size={'height':n,'width':n},return_tensors='pt').to('cuda');assert v.pixel_values.shape[-2:]==(n,n);z=m(**v).logits;l=torch.nn.functional.interpolate(z,(pic.height,pic.width),mode='bilinear',align_corners=False).argmax(1)[0];out=(l==5).cpu().numpy();torch.cuda.synchronize();return out,1000*(time.perf_counter()-t)
 return forward

