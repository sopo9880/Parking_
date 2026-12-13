"""Frozen layout extension for existing time-validated position links.

One stream per view. No parking/ID annotations, initial count or map data.
The returned correspondences and numbers concern recurring image locations.
"""
from functools import lru_cache
from itertools import combinations
import sys
from pathlib import Path
import json
import argparse
from time import perf_counter
from layout import array, SUPPORT
from temporal_fit import OPTIONS, analyze, bridge, prepare
from storage import SRC, save

sys.path.append(str(SRC.parent/'clock_geometry'))
from three import fit, infer
from steady import fit_steady


def edge_set(links):
    return {tuple(sorted((tuple(a),tuple(b)))) for a,b in links}


@lru_cache(maxsize=256)
def check_pair(x,y,links,mode):
    result=analyze(array(x),array(y),[list(p) for p in links],mode)
    return result['proposed'] if result['eligible'] else []


def supplement(record, option):
    """Never infer more when there is no temporal alignment or unresolved structure."""
    if option not in OPTIONS:
        raise ValueError('Unknown position support mode')
    if record['stamp']!='candidate_location_only':
        return [],0
    endpoint,method=option.split('_')
    views=record['views']
    if len(views)!=3 or len(set(views))!=3 or views!=sorted(views):
        raise ValueError('Require three ascending view names')
    xy={c:tuple(map(tuple,prepare(record['locations'][str(c)],endpoint))) for c in views}
    edges={p:[] for p in combinations(views,2)}
    for (a,i),(b,j) in record['retained']:
        edges[a,b].append([i,j])
    extra={}
    for (a,b),links in edges.items():
        extra[a,b]=check_pair(xy[a],xy[b],tuple(map(tuple,links)),method) if len(links)>=SUPPORT else []
    candidate,rejected=bridge(views,edges,extra)
    if edge_set(record['retained'])&edge_set(candidate):
        raise ValueError('Reused an existing relationship')
    return candidate,rejected


def build(records, baseline='steady', method='bottom_plane'):
    start=perf_counter()
    if baseline not in ('steady','ordinary'):
        raise ValueError('Invalid time evidence')
    model=(fit_steady if baseline=='steady' else fit)(records)
    base=perf_counter()
    additional,conflicts=supplement(model,method)
    stage=dict(date_evidence_seconds=base-start,geometry_seconds=perf_counter()-base)
    return dict(source=model, temporal_strategy=baseline, position_method=method,
                additional=additional,conflicts=conflicts),stage


def snapshot(bundle, rows):
    src=bundle['source']
    base=infer(src,rows)
    if base.get('active_locations') is None:
        return dict(original=base,updated=None,unique_vehicles=None,facility_total=None,physical_xy=None)
    updated=infer(dict(src,retained=src['retained']+bundle['additional']),rows)
    assert base['active_locations']==updated['active_locations']
    return dict(original=base, updated=updated,
        incremental_locations_removed=base['candidate_location_count']-updated['candidate_location_count'],
        unique_vehicles=None,facility_total=None,physical_xy=None)


def cli():
    cli=argparse.ArgumentParser(description='Private three-camera research location experiment')
    cli.add_argument('stage',choices=('initialize','now'))
    cli.add_argument('--jsonl',type=Path,required=True)
    cli.add_argument('--model',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    out=args.out.resolve()
    if out.exists() or out.is_relative_to(SRC.parents[1]) or any((p/'.git').exists() for p in out.parents):
        raise FileExistsError('Provide a new local output outside a repository')
    rows=[json.loads(v) for v in args.jsonl.read_text('utf-8-sig').splitlines() if v.strip()]
    if args.stage=='initialize' and args.model is None:
        model,stage=build(rows)
        output=dict(**model,profile=stage)
        print('Position status:',model['source']['stamp'],'additional:',len(model['additional']))
    elif args.stage=='now' and args.model:
        from storage import read
        model=read(args.model)
        if model['additional']!=supplement(model['source'],model['position_method'])[0]:
            raise ValueError('Inconsistent model file')
        output=snapshot(model,rows)
        print('Position status:',output['original']['status'],'facility total: UNKNOWN')
    else:
        cli.error('Use --model only for now')
    save(out,output)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli()
