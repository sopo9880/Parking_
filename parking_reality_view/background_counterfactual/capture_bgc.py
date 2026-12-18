from bc_io import *
from bg_math import *
def main():
 C.mkdir(exist_ok=True);os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(C/'settings'));check(IMG);check(DET);assert sha(WEIGHT)==WPD
 from ultralytics import YOLO
 import torch
 assert torch.cuda.is_available();cv2.setNumThreads(1);model=YOLO(str(WEIGHT));saved=json.loads(DET.read_bytes());physics=0
 def predict(im):
  nonlocal physics;rr=model.predict(im.copy(),device=0,imgsz=960,quantize=16,conf=.25,iou=.6,classes=[2,3,5,7],verbose=False)[0];physics+=1
  x=rr.boxes.data.cpu().numpy().astype(float).reshape(-1,6);return x[x[:,5]==2].tolist()
 packet={};gate=[]
 with zipfile.ZipFile(IMG) as z:
  for c in range(6):
   cal=C/f'cal-{c}.json'
   if not cal.exists():dump(cal,predict(image(z,c,122)))
   b=asbox(json.loads(cal.read_bytes()));ref=asbox(saved[f'{c}:0:-1']);hits=count(b,ref,.98);gate.append(dict(expected=len(ref),actual=len(b),match=hits));print('cal',c,gate[-1],flush=True)
  assert all(t['expected']==t['actual']==t['match'] for t in gate),'incompatible original detection engine'
  for c in range(6):
   ims=np.stack([image(z,c,i) for i in range(1,122)]);dev=C/f'dev-{c}.json'
   if not dev.exists():dump(dev,[predict(im) for im in ims])
   bb=json.loads(dev.read_bytes());A,K,valid,med=build(ims,bb);mats=C/f'matrix-{c}.npz';np.savez_compressed(mats,A=A,K=K,valid=valid,med=med)
   bk=C/f'probes-{c}.json'
   if not bk.exists():dump(bk,{k:predict(v) for k,v in [('M',A),('K',K),('D',ims[med])]})
   probes=json.loads(bk.read_bytes());flags=[]
   for t in range(121):
    curr=asbox(saved[f'{c}:{t}:-1']);ss={k:(pair(curr,asbox(vals))>=.5).any(1) for k,vals in probes.items()};ok=np.array([available(r,valid) for r in curr],bool);flags.append(dict(M=ss['M'].tolist(),K=(ss['K']&ok).tolist(),D=ss['D'].tolist(),K_geom=ss['K'].tolist(),supported=ok.tolist()))
   packet[str(c)]=dict(flags=flags,development=sha(dev),probes=sha(bk),probe_counts={k:len(v) for k,v in probes.items()},pixels_supported=int((valid>=15).sum()),medoid=med);print('captured',c,len(bb),flush=True)
 f=C/'choices.json';dump(f,dict(camera=packet,compatibility=gate));(C/'seal.txt').write_text(sha(f),encoding='ascii');print('sealed',sha(f),'new GPU calls',physics,flush=True)
if __name__=='__main__':main()
