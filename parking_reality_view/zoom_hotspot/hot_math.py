import numpy as np
CAMS=('cam1','cam3','cam5','cam7','cam9')
def ids(b,sh):
 z=np.asarray(b,float).reshape(-1,4);c=(z[:,:2]+z[:,2:])/2;return (c[:,0]>=sh[1]//2).astype(int)+2*(c[:,1]>=sh[0]//2)
def best(rewards):return int(np.argmax(np.sum(rewards,axis=0)))
def donor(g):return (CAMS[(CAMS.index(g)+1)%len(CAMS)] if g in CAMS else {'pucpr':'ufpr04','ufpr04':'pucpr'}[g])
def oracle(c):return int(np.argmax(c))

