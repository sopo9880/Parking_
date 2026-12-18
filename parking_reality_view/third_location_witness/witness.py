"""Join two anonymous parking-location correspondences. No annotation reader or vehicle IDs."""
def path(left,right,n,shift=0):
    result={}
    f={i:(k,s) for i,k,s in left};g={k:(j,s) for k,j,s in right}
    for i,(k,s) in f.items():
        h=(k+shift)%n if n else -1
        if h in g:
            j,t=g[h];result[(i,j)]=(k,h,s+t)
    return result

def adjudicate(direct,seed,rank,normal,negative):
    used_i={i for i,_ in seed};used_j={j for _,j in seed}
    di={i for i,_ in direct};dj={j for _,j in direct}
    def tuples(p,keys):
        return sorted([i,j,*p[i,j][:2]] for i,j in keys)
    wc={k for k in direct if k in normal and 'S' in normal[k][2]}
    ways={'W':tuples(normal,wc),'G':tuples(normal,set(direct)&set(normal)),
          'N':tuples(negative,{k for k in direct if k in negative and 'S' in negative[k][2]}),
          'D':sorted([i,j,-1,-1] for i,j in direct),
          'Q':sorted([i,j,-1,-1] for i,j in sorted(direct,key=lambda k:(rank[k],k))[:len(wc)]),
          'E':tuples(normal,{(i,j) for (i,j),(_,_,s) in normal.items() if 'S' in s and i not in used_i|di and j not in used_j|dj})}
    return ways
