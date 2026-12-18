from spio import *
def main():
 import requests,hashlib
 W.mkdir(parents=True,exist_ok=True);api=requests.get(f'https://huggingface.co/api/models/{NAME}/revision/{REV}',params={'blobs':'true'},timeout=30);api.raise_for_status();m=api.json();assert not m.get('gated') and m['sha']==REV;items={q['rfilename']:q for q in m['siblings']}
 for fn in ['config.json','preprocessor_config.json','pytorch_model.bin','README.md']:
  a=items[fn];f=W/fn
  if f.exists():body=f.read_bytes()
  else:
   resp=requests.get(f'https://huggingface.co/{NAME}/resolve/{REV}/{fn}',timeout=(15,100));resp.raise_for_status();body=resp.content
  assert len(body)==a['size']
  if fn.endswith('.bin'):assert hashlib.sha256(body).hexdigest()==MODEL_SHA==a['lfs']['sha256']
  else:assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\x00'+body).hexdigest()==a['blobId']
  if not f.exists():f.write_bytes(body)
 print('Public files verified; no uploads',REV)
if __name__=='__main__':main()
