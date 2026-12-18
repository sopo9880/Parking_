"""Nodes are (camera, automatic anchor); all grouping decisions are reference-free."""
def group(native,issued,edges):
    native=set(native);issued=set(issued);assert native<=issued
    pairs={tuple(sorted((a,b))) for a,b in edges if a in issued and b in issued and a[0]!=b[0]}
    def linked(a,b):return tuple(sorted((a,b))) in pairs
    claims={};coverage={'zero':0,'one':0,'many':0,'ambiguous_fanout':0}
    for a in sorted(issued-native):
        src=[q for q in sorted(native) if linked(a,q)]
        coverage['zero' if not src else 'one' if len(src)==1 else 'many']+=1
        if len(src)==1:claims.setdefault(src[0],[]).append(a)
    l=[];used=set()
    for q,kids in sorted(claims.items()):
        if len({a[0] for a in kids})!=len(kids):coverage['ambiguous_fanout']+=len(kids);continue
        l.append(sorted([q]+kids));used.update([q]+kids)
    l.extend([[a] for a in sorted(issued-used)])
    g=[];left=set(issued)
    for q in sorted(issued):
        if q not in left:continue
        left.remove(q);part=[q]
        for a in sorted(left.copy()):
            if all(z[0]!=a[0] and linked(a,z) for z in part):part.append(a);left.remove(a)
        g.append(part)
    return {'B':[[a] for a in sorted(native)],'O':[[a] for a in sorted(issued)],'L':sorted(l),'G':sorted(g)},coverage
