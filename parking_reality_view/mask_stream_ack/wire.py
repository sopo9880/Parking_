import struct,zlib
from collections import Counter,OrderedDict
import numpy as np
HEADER=struct.Struct('>2sBBiiHHI');ACK=8;MODES=['clean','single','burst'];ARMS=['K','D','C','A']
def dropped(t,k):
 if k not in MODES:raise ValueError('mode')
 return (k=='single'and t%11==5)or(k=='burst'and 7<=t%31<=9)
def change(a,b):
 if len(a)!=len(b):raise ValueError('shape')
 return (np.frombuffer(a,np.uint8)^np.frombuffer(b,np.uint8)).tobytes()
def unpack_packet(wire,cache):
 if len(wire)<HEADER.size:raise ValueError('short header')
 sig,version,isdelta,i,j,w,h,crc=HEADER.unpack_from(wire);n=(w*h+7)//8
 if sig!=b'MA'or version!=1 or isdelta not in (0,1)or not(0<=i and w and h and n<=2**21)or(isdelta and not 0<=j<i)or(not isdelta and j!=-1):raise ValueError('unsupported header')
 if isdelta and j not in cache:return i,None
 dec=zlib.decompressobj();b=dec.decompress(wire[HEADER.size:],n+1)
 if not dec.eof or dec.unused_data or dec.unconsumed_tail or len(b)!=n:raise ValueError('data length')
 if isdelta:b=change(b,cache[j])
 if zlib.crc32(b)!=crc:raise ValueError('source crc')
 return i,b
def stream(frames,w,h):
 if not frames or any(len(f)!=(w*h+7)//8 for f in frames):raise ValueError('shape')
 keys=[zlib.compress(a,6)for a in frames];crcs=[zlib.crc32(a)for a in frames];deltas={}
 def packet(t,j,choice):
    k=keys[t]
    if j>=0:
       if(t,j)not in deltas:deltas[t,j]=zlib.compress(change(frames[t],frames[j]),6)
       v=deltas[t,j]
       if not choice or len(v)<len(k):return j,HEADER.pack(b'MA',1,1,t,j,w,h,crcs[t])+v
    return -1,HEADER.pack(b'MA',1,0,t,-1,w,h,crcs[t])+k
 result={}
 for mode in MODES:
    result[mode]={}
    for arm in ARMS:
       cc={name:0 for name in ('sent','lost','accepted','missing_reference','keys','deltas','forward_bytes','ack_bytes','wrong','max_run')};cache=OrderedDict();acked=-1;run=0
       for t,truth in enumerate(frames):
          ref=-1 if arm=='K'or t==0 else(acked if arm=='A'else(-1 if t%8==0 else t-1));j,buf=packet(t,ref,arm in ('A','C'));cc['keys'if j<0 else'deltas']+=1;cc['forward_bytes']+=len(buf);cc['sent']+=1
          if dropped(t,mode):cc['lost']+=1;ok=False
          else:
             idx,new=unpack_packet(buf,cache);assert idx==t;ok=new is not None
             if not ok:cc['missing_reference']+=1
             else:
                raw=zlib.decompress(buf[HEADER.size:]);other=(int.from_bytes(raw,'big')^int.from_bytes(cache[j],'big')).to_bytes(len(truth),'big')if j>=0 else raw
                if new!=truth or other!=truth:cc['wrong']+=1;raise ValueError('accepted a different source mask')
                cc['accepted']+=1;cache[t]=new
                if len(cache)>8:cache.popitem(last=False)
                if arm=='A':acked=t;cc['ack_bytes']+=ACK
          run=0 if ok else run+1;cc['max_run']=max(run,cc['max_run'])
       assert cc['accepted']+cc['lost']+cc['missing_reference']==cc['sent'];result[mode][arm]=cc
 return result
def aggregate(groups):
 out={}
 for s,rows in groups.items():
    out[s]={}
    for mode in MODES:
       out[s][mode]={}
       for a in ARMS:
          vals=[r[mode][a]for r in rows];q={n:(max(v[n]for v in vals)if n=='max_run'else sum(v[n]for v in vals))for n in vals[0]};q['bytes']=q['forward_bytes']+q['ack_bytes'];out[s][mode][a]=q
 return out
def criteria(out):
 f=out['field'];p=out['public'];return [
 all(v['wrong']==0 for s in out.values()for m in s.values()for v in m.values()),
 all(m['A']['accepted']==m['K']['accepted']for s in out.values()for m in s.values()),
 f['clean']['A']['bytes']<=.8*f['clean']['K']['bytes'],
 p['clean']['A']['bytes']<=.9*p['clean']['K']['bytes'],
 all(m['A']['bytes']<=m['K']['bytes']for s in out.values()for m in s.values()),
 all(m['A']['missing_reference']==0 for s in out.values()for m in s.values())and any(s['burst']['D']['missing_reference']>0 for s in out.values())]

