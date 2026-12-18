"""Bounded or FIFO scheduling of packet k(tick, camera). Injected arrival is not capture time."""
from collections import deque
def releases(hz):
    if hz<=0:raise ValueError('rate')
    s=[]
    for i in range(40):
        for c in range(3):
            extra=2.3 if c==1 and (8<=i<=11 or 28<=i<=30) else 1.25 if c==2 and i in (16,32) else 0
            s.append(((i+(0,.2,.45)[c]+extra)/hz,c,i))
    return sorted(s)
class Queue:
    def __init__(self,k):
        if k not in 'FNQA':raise ValueError('policy')
        self.k=k;self.f=deque();self.pending={};self.last=[-1]*3;self.cursor=0;self.drops=0
    def admit(self,c,i):
        if self.k=='F':self.f.append((c,i));return
        v=self.pending.get(c,-1)
        if self.k in 'QA' and i<=max(self.last[c],v):self.drops+=1;return
        if v>=0:self.drops+=1
        self.pending[c]=i
    def pop(self):
        if self.k=='F':return self.f.popleft() if self.f else None
        if not self.pending:return None
        c=min(self.pending,key=lambda j:((self.last[j] if self.k=='A' else 0),(j-self.cursor)%3))
        v=self.pending.pop(c);self.cursor=(c+1)%3;return c,v
    def complete(self,c,i):self.last[c]=max(i,self.last[c])
def usable(now,src):
    return min(src)>=0 and now-max(src)>=0 and now-min(src)<=2 and max(src)-min(src)<=1
