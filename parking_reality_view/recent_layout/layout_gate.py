import numpy as np
from scipy.optimize import linear_sum_assignment
def similarity(a,b):
    a,b=[np.asarray(v,float).reshape(-1,2) for v in (a,b)]
    if not len(a) or not len(b):return 0.,0
    d=np.linalg.norm(a[:,None]-b[None],axis=2);ok=d<=3.;i,j=linear_sum_assignment(np.where(ok,d,(min(len(a),len(b))+1)*4));n=int(ok[i,j].sum())
    return 2*n/(len(a)+len(b)),n
def choose(old_recent,within):
    return 'O' if old_recent>=.6 else 'R' if within>=.65 else 'U'

