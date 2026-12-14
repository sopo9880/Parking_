"""Make machine-readable comparisons from aggregates, using only the standard library."""
import csv
import io

VIEWS=('top_left','bottom_left','bottom_right','pooled','sum')
MODES=('A','B','C','D','E','Cpast','Dpast','Dsame')


def field(data):
    extra=data['site-check']
    res=data['site']['scopes']['held']
    for i,view in enumerate(VIEWS):
        row=res['views'][i] if i<3 else res[view]
        alt=extra['auxiliary_only']
        small=alt['views'][i] if i<3 else alt[view]
        for key,t in [('A',row['direct']),('reduced_alone',small),('B',row['local_extension'])]:
            yield dict(series=view,source=key,**t)


def shifts(data):
    for view,r in data['site-check']['rotation'].items():
        yield dict(measure=view,**r)


def visibility(data):
    for policy,r in data['site-check']['neighboring']['per_condition'].items():
        yield dict(category=policy,**{key:r.get(key,0) for key in (
            'all','complete','incomplete','both','prior_only','later_only','neither','eight',
            'prior_samples','later_samples','locations_used','largest_position_contribution')})


def rows(data):
    for first in ('full','small'):
        for links in ('standard','consensus'):
            group=data['results']['by_input'][first][links]
            for name in MODES:
                yield first,links,name,group['policies'][name]


def public_views(data):
    for first,links,name,z in rows(data):
        for v,key in [('three_camera_bundles','photos'),('unrepeated_photo_union','de_repeated')]:
            record=z[key]
            yield dict(primary=first,graph=links,policy=name,aggregation=v,**{k:record.get(k,0) for k in (
                'all_photos','rated','truth','submitted','tp','fp','fn','precision','recall','mae','rmse',
                'exact','complete','requested','admitted','found','already_matched','competing',
                'no_match','outside','proposal_missing_file','new_precision')})


def public_places(data):
    for first,links,name,z in rows(data):
        a=z['assigned']
        yield dict(primary=first,graph=links,policy=name,bundles=a['n'],all_mae=z['all']['mae'],
           all_rmse=z['all']['rmse'],all_exact=z['all']['exact'],coded_mae=a['mae'],
           coded_rmse=a['rmse'],coded_exact=a['exact'],gained=a['list_gained'],lost=a['list_lost'],
           **z['locations'])


def bounds(data):
    for mode,t in data['limits']['feasibility'].items():
        for name in VIEWS:
            rec=t[name]
            transition=rec.get('changes',{})
            floor=transition.get('compatible_ceiling',{})
            yield dict(policy=mode,scope=name,**{k:v for k,v in rec.items() if k!='changes'},
                changed=transition.get('changed'),unchanged=transition.get('unchanged'),
                max_exact_delta=floor.get('all_amount'),max_direction_at_change=floor.get('changed_direction'),
                max_amount_at_change=floor.get('changed_amount'),min_spurious=transition.get('spurious_minimum'),
                max_simultaneous=t['simultaneous_ceiling'] if name=='sum' else None)


def text(records):
    it=iter(records)
    first=next(it)
    buffer=io.StringIO(newline='')
    output=csv.DictWriter(buffer,fieldnames=first.keys(),lineterminator='\n')
    output.writeheader()
    output.writerow(first)
    output.writerows(it)
    return buffer.getvalue()


def sheets(data):
    return {name+'.csv':text(fn(data)) for name,fn in
        [('field',field),('shifts',shifts),('locations',visibility),
         ('public-cars',public_views),('public-positions',public_places),('limits',bounds)]}
