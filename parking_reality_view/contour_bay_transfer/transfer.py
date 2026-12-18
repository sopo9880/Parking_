def centre(b):return [(b[0]+b[2])/2,(b[1]+b[3])/2]
def midpoint(a,b):return None if a is None or b is None else [(x+y)/2 for x,y in zip(a,b,strict=True)]
def classify(v,j):
 if v is None:return 'absent'
 n=sum(bool(x) for x in v);return 'own' if n==1 and v[j] else 'other' if n==1 else 'multi' if n>1 else 'outside'

