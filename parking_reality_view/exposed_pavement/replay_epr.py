from ep_io import *
def main():
 f=model();offset=0;n=0
 for name in vb.SETS:
  im=image_list(name)
  for j in (17,193):
   _,_,pic=vb.read(im[j]);assert np.array_equal(f(pic),np.asarray(Image.open(D/f'{offset+j:03d}.png')));n+=1
  offset+=256
 a=json.loads((D/'audit_cpu.json').read_bytes());a['gpu_replayed']=n;dump(O/'audit.json',a);print(a)
if __name__=='__main__':main()

