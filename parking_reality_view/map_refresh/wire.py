"""Bounded absolute, independently decodable grid messages. Not a network service."""
import struct,hashlib,math
N=24
def chunks(a):
 if len(a)!=192 or any(v not in (0,1,2) for v in a):raise ValueError('map')
 return [tuple(map(int,a[i:i+8])) for i in range(0,192,8)]
def word(a):return sum(x<<(2*j) for j,x in enumerate(a))
def packet(t,blocks,ids):
 full=ids is None
 if not full and (len(set(ids))!=5 or len(ids)!=5 or any(not 0<=v<24 for v in ids)):raise ValueError('ids')
 b=bytearray(struct.pack('<BI',1 if full else 2,t))
 for i in (range(N) if full else ids):
    if not full:b.append(i)
    b.extend(struct.pack('<H',word(blocks[i])))
 return bytes(b)
def decode(b):
 if len(b)<5:raise ValueError('header')
 typ,t=struct.unpack_from('<BI',b)
 if (typ,len(b)) not in ((1,53),(2,20)):raise ValueError('size')
 out={};off=5
 for n in range(24 if typ==1 else 5):
    i=n if typ==1 else b[off];off+=int(typ==2);w=struct.unpack_from('<H',b,off)[0];off+=2
    v=tuple((w>>(2*j))&3 for j in range(8))
    if i>=24 or i in out or 3 in v:raise ValueError('bad data')
    out[i]=v
 return t,out
def crossdecode(b):
 typ=b[0];full=typ==1;out={}
 for j in range(24 if full else 5):
    k=5+(2 if full else 3)*j;i=j if full else b[k];w=b[k+(not full):k+(not full)+2]
    v=[]
    for a in w:
        for _ in range(4):a,z=divmod(a,4);v.append(z)
    out[i]=tuple(v)
 return int.from_bytes(b[1:5],'little'),out
def pick(mode,t,cur,sent,ss):
 if mode=='F':return None
 if mode=='R':return [(5*t+j)%N for j in range(5)]
 changes=[sum(x!=y for x,y in zip(a,b)) for a,b in zip(cur,sent)]
 order=sorted(range(N),key=lambda j:(-changes[j],ss[j],j))
 if mode=='M':
    oldest=sorted(range(N),key=lambda j:(ss[j],j))[:2];ans=oldest+[j for j in order if j not in oldest][:3]
 else:ans=order[:5]
 # independent greedy extraction without sorted order
 ref=[];avail=set(range(N))
 for k in range(5):
    j=min(avail,key=lambda j:(ss[j],j) if mode=='M' and k<2 else (-sum(x!=y for x,y in zip(cur[j],sent[j])),ss[j],j));ref.append(j);avail.remove(j)
 assert ans==ref
 return ans
def loss(group,t,kind):
 v=int.from_bytes(hashlib.sha256(f'MR01|{group}|{t}'.encode()).digest()[:8],'big')/2**64
 if kind=='clean':return False
 if kind=='iid':return v<.15
 if kind=='burst':return 5<=t<=7 or v<.1
 raise ValueError(kind)
def simulate(seq,group,mode,kind):
 rx=[(3,)*8]*N;tx=rx.copy();rt=[-100]*N;tt=rt.copy();last=None
 for t,screen in enumerate(seq):
    cur=chunks(screen);ids=pick(mode,t,cur,tx,tt);b=packet(t,cur,ids);idx,updates=decode(b)
    assert (idx,updates)==crossdecode(b) and idx==t and all(cur[j]==v for j,v in updates.items())
    lost=loss(group,t,kind)
    for j,v in updates.items():
        if mode!='A' or not lost:tx[j]=v;tt[j]=t
        if not lost:rx[j]=v;rt[j]=t
    view=sum((v if t-rt[j]<=5 else (3,)*8 for j,v in enumerate(rx)),())
    changed=[False]*192 if last is None else [v!=q for v,q in zip(screen,last)]
    cnt=[1,1-int(lost),len(b),192,sum(v==q for v,q in zip(view,screen)),sum(changed),sum(a and v==q for a,v,q in zip(changed,view,screen)),sum(v<=1 and v!=q for v,q in zip(view,screen)),view.count(3)]
    yield t,view,cnt
    last=screen

