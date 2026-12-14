"""Alternative post-seal checks. Bipartite augmenting paths, manual regions and set partitions."""
from collections import Counter, defaultdict
from math import isclose, sqrt

from project import LAB, METHODS, digest, hashes, read_json, write_json
from acquire import load as inputs
from decisions import STAMP, SUBSETS, archives, lookup, tick, verify
from resample import files, MARK
from audit import cardinality
from peers import partition
from parking_refs import load, match
from rate import public_labels
from annotations import release
from verify import open_seal


def inside(box, area, full=False):
    x1,y1,x2,y2 = box
    a,b,c,d = area
    if full:
        return x1>=a and y1>=b and x2<=c and y2<=d
    return a<=(x1+x2)*.5<=c and b<=(y1+y2)*.5<=d


def image_counts(row, truth, rect=None, full=False, paired=False, ties=None):
    """Count maximum possible hits from scratch, separate from the frozen primary allocation."""
    def filter_boxes(rows):
        ok = [r[:4] for r in rows]
        return ok if rect is None else [r for r in ok if inside(r,rect,full)]
    scene = row['evidence']
    keep = scene['methods']
    assert not keep['A'] and len(keep['C'])==len(keep['D'])
    assert keep['D']==keep['B'][:len(keep['C'])]
    for j, b in enumerate(scene['additions']):
        sources = [src for src,_ in b['voters']]
        assert len(sources) == len(set(sources)) and (j in keep['C'])==(len(sources)>=2)
    main = row['frame' if paired else 'native']
    extra = scene['additions']
    # The region is defined on the labels, before resizing. Do not change the set with control dimensions.
    known = truth
    memory = {}
    for method in METHODS:
        z = tuple(keep[method])
        if z not in memory:
            pred = filter_boxes(main + [extra[j]['box'] for j in z])
            count = cardinality(pred, known)
            if paired:
                # Score on the declared original-image grid. Log (do not correct) disagreement
                # if IoU is instead evaluated at the reduced resolution.
                scale = [1000/360,750/270]*2
                source = [[x*f for x,f in zip(p,scale,strict=True)] for p in pred]
                ref = [[x*f for x,f in zip(p,scale,strict=True)] for p in known]
                native_count = cardinality(source,ref)
                if count!=native_count:
                    ties['reduced_tp_minus_original_grid']+=count-native_count
                    ties['evaluations_affected']+=1
                count = native_count
            memory[z] = Counter(n=1, displayed=len(pred), reference=len(known), free_tp=count,
                       free_joint=int(len(pred)==len(known)==count), exact=int(len(pred)==len(known)),
                       absolute=abs(len(pred)-len(known)),sq=(len(pred)-len(known))**2)
        yield method, memory[z]


def compare(rows, scores, paired=False):
    cnr, epfl = public_labels()
    other = {} if paired else release(open_seal()[2])[0]
    totals = defaultdict(Counter)
    missing = Counter()
    boundary = Counter()
    ties = Counter()
    for row in rows:
        code, key = row['dataset'], row['key']
        if code=='cnr':
            if tick(key) not in cnr:
                missing['cnr']+=1
                continue
            area, boxes = cnr[tick(key)]
            domain = [360,270]*2 if paired else [1000,750]*2
            for region in ['center','full']:
                eligible = [inside(box,area,region=='full') for box in boxes]
                alternative = [inside(box,area*domain,region=='full') for box in boxes*domain]
                for box,a,b in zip(boxes,eligible,alternative,strict=True):
                    if a!=b:
                        coords = box if region=='full' else (box[:2]+box[2:])[[0,1,0,1]]*.5
                        assert min(abs(coords-area))==0
                        boundary[region+('_included' if a else '_excluded')] += 1
                truth = (boxes[eligible]*domain).tolist()
                for k,b in image_counts(row,truth,(area*domain).tolist(),region=='full',paired,ties):
                    totals['cnr_'+region,k].update(b)
        elif code=='epfl':
            refs = epfl[key].tolist() if key in epfl else []
            for k,b in image_counts(row,refs):
                totals['epfl_all',k].update(b)
                if key in epfl:
                    totals['epfl_file',k].update(b)
        elif code=='ndis':
            if other[key].has_instances:
                for k,b in image_counts(row,other[key].boxes):
                    totals['ndis_position',k].update(b)
            else:
                missing['ndis']+=1
        else:
            raise AssertionError('Unexpected input')
    for (name,k), c in totals.items():
        ref = scores[name][k]
        for stat,v in c.items():
            if stat=='sq':
                assert isclose(sqrt(v/c['n']),ref['rmse'])
            else:
                expected = (ref['positions'] if stat.startswith('free_') else ref)[stat]
                assert expected == v, (name,k,stat,v,expected)
    return dict(checked={n:c['n'] for (n,k),c in totals.items() if k=='A'}, not_position_scored=missing,
                on_boundary_if_resized=boundary, distinct_set_ties=ties,methods=list(METHODS), comparisons=sum(c['n'] for c in totals.values()))


def occupied(tri, ref):
    _,_,positions,_,graphs,table,_ = archives()
    rects, truth = load()
    ids = {(c,i):j for c,anchors in positions.items() for i,j in match(anchors, rects[c])[0].items()}
    corrected = defaultdict(Counter)
    for j,row in enumerate(table):
        photos = lookup(row)
        if not all(k in truth for k in photos.values()):
            continue
        expected = {i for k in photos.values() for i,on in truth[k].items() if on}
        edges = graphs['standard'][tuple(row['cameras'])]
        original = {tuple(p) for p in row['active']}
        previous = {}
        for m in METHODS:
            s = tri[m]['scenarios'][j]
            for name in SUBSETS:
                extra = frozenset(map(tuple,s['more'][name]))
                if extra not in previous:
                    groups = partition(original|extra,edges)
                    labels = [{ids[x] for x in cluster if x in ids} for cluster in groups]
                    distinct = set().union(*labels)
                    located = sum(bool(q) for q in labels)
                    aligned = sum(map(len,labels))
                    repeated = aligned-len(distinct)
                    clash = aligned-located
                    delta = located-len(expected)
                    obs = Counter(total=len(groups), truth=len(expected), known_count=located,
                        seen_on_free=len(distinct-expected), missed_occupied=len(expected-distinct),
                        remaining_duplicates=repeated, collapsed_different=clash,
                        exact_locations=int(distinct==expected and not clash and not repeated),
                        unknown_only=len(groups)-located)
                    previous[extra] = obs, Counter(n=1, absolute=abs(delta), exact=int(delta==0), sq=delta*delta)
                obs, stat = previous[extra]
                assert s['counts'][name]==obs['total']
                if name=='direct':
                    assert s['counts'][name]==row['guarded']['count']
                corrected[m,name,'account'].update(obs)
                corrected[m,name,'mapped'].update(stat)
    for (m,name,scope),counts in corrected.items():
        base = ref[m][name][scope]
        for key,n in counts.items():
            if key=='sq':
                assert isclose(sqrt(n/counts['n']),base['rmse'])
            else:
                assert base[key]==n, (m,name,scope,key,base[key],n)
    return dict(triples=corrected['A','all','mapped']['n'], policies=len(SUBSETS)*len(METHODS),
                combinations=sum(c['n'] for (m,s,f),c in corrected.items() if f=='mapped'))


def run():
    source,_ = verify()
    measured = read_json(LAB/'metrics.json')
    small = read_json(LAB/'scale.json')
    assert small['parent_seal']==measured['seal']==digest(STAMP)
    assert small['seal']==digest(MARK)
    first = inputs()
    control = list(files())
    assert [r['sha'] for r in first if r['dataset']=='cnr']==[r['source'] for r in control]
    assert [r['key'] for r in first]==[r['key'] for r in source['photos'] if r['dataset']!='ndis']
    image = compare(source['photos'],measured['totals'])
    print('Original verified',image,flush=True)
    scale = compare(control,small['totals'],True)
    print('Scale verified',scale,flush=True)
    level = occupied(source['tri'],measured['occupancy'])
    print('Positions verified',level)
    write_json(LAB/'recount.json',dict(image=image,paired=scale,physical=level,
               stamps={n:digest(LAB/(n+'.json')) for n in ['metrics','scale','diagnostics','peers']},
               source=hashes('recount.py','../vehicle_evidence/audit.py','peers.py')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
