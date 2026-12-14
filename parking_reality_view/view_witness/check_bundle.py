"""Read the public release only. Python standard library suffices."""
from hashlib import sha256
from math import isclose, sqrt
import re
from struct import unpack
from html.parser import HTMLParser
from record import PUBLIC as ROOT, HERE, read
from publish import verify_provenance, scan, INCLUDE
from tables import MODES, sheets
from make_page import render

CHARTS=('field','time','position','cars','union','limits')
DOCUMENTS=('README.md','validation.md','journal.md')


def basic(t):
    assert t['n']==t['over']+t['under']+t['exact']
    assert 0<=t['exact']<=t['within_one']<=t['n']
    assert abs(t['signed_mean'])<=t['mae']+1e-10 and t['mae']<=t['rmse']+1e-10
    for val in (t['mae'],t['rmse']**2,t['signed_mean']):
        assert isclose(val*t['n'],round(val*t['n']),abs_tol=1e-9)


def site(z):
    video=z['panels-seal']
    assert video['successful_peer_links']==z['scope']['site_camera_correspondences_validated']==0
    assert video['panels']==video['monitor_frames']*3==video['reconciled_panels']==498
    assert sum(z['site']['windows'].values())==video['aux_boxes']
    s=z['site']['scopes']
    for key,n in [('initial',30),('held',94),('all',124)]:
        t=s[key]
        assert t['sum']['direct']['n']==n and t['pooled']['direct']['n']==3*n
        for v in [*t['views'],t['sum'],t['pooled']]:
            x,y,r=v['direct'],v['local_extension'],v['change']
            basic(x)
            basic(y)
            assert r['altered']==r['improved']+r['worsened']+r['unchanged']<=r['added']
            assert isclose((y['mae']-x['mae'])*x['n'],r['delta_abs'],abs_tol=1e-9)
            assert isclose((y['signed_mean']-x['signed_mean'])*x['n'],r['added'],abs_tol=1e-9)
        assert t['pooled']['change']['added']==t['sum']['change']['added']==sum(
            v['change']['added'] for v in t['views'])
        for stage in ['direct','local_extension']:
            assert sum(v[stage]['exact'] for v in t['views'])==t['pooled'][stage]['exact']
            assert isclose(sum(v[stage]['mae'] for v in t['views']),3*t['pooled'][stage]['mae'])
        for v in [*t['views'],t['sum']]:
            for stage in ('base_moves','new_moves'):
                assert n-1==sum(r['n'] for r in v[stage].values())
                for r in v[stage].values():
                    assert sum(r.values())==2*r['n']
    assert all(z['site'][v] is None for v in ('identity','site_unique','vehicle_precision','physical_xy'))
    t=s['held']
    check=z['site-check']
    aux=check['auxiliary_only']
    for v in [*aux['views'],aux['sum'],aux['pooled']]:basic(v)
    for key,v in zip(('camera_1','camera_2','camera_3','sum','pooled'),[*t['views'],t['sum'],t['pooled']]):
        r=check['rotation'][key]
        assert r['lower']+r['equal']+r['higher']==r['control_count']==93
        assert r['minimum']<=r['median']<=r['maximum']
        assert r['actual_abs']/r['n']==r['actual_mae']==v['local_extension']['mae']
    vals=check['neighboring']['per_condition']
    assert sum(v['complete'] for v in vals.values())==92*49
    for v in vals.values():
        assert v['complete']+v['incomplete']==v['all']
        assert v['complete']==v['both']+v['prior_only']+v['later_only']+v['neither']
        assert v['eight']<=v['both']
    local=z['local-check']
    assert local['inspected']==z['playback']['rows']==94
    assert local['photos']==z['playback']['checked']==282
    assert local['extra']==vals['additional']['all']==t['sum']['change']['added']==73
    assert local['thumbs']==z['playback']['thumbnail_count']
    assert local['errors']==local['corrupt']==local['network_requests']==0
    for test,k in (('both','both'),('all_eight','eight')):
        v=z['place']['site'][test]
        assert v['with_evidence']==vals['additional'][k]
        assert v['other_with_evidence']==vals['absent'][k]
        assert v['added']+v['other']==v['opportunities']
        assert v['always']+v['mixed_places']==v['selected_places']
        f=v['distribution']
        assert isclose(sum(f),1) and isclose(sum(i*m for i,m in enumerate(f)),v['expected'])
        assert isclose(sum(f[v['with_evidence']:]),v['independent_mass_at_or_above_observed'])
    assert z['site']['positions']['held']['gained_box']==check['attribution']['actual_auxiliary']==1


def limits(z):
    tests=z['limits']
    assert tests['post_evaluation_only'] and not tests['corrected_output']
    x,y=[tests['feasibility'][k] for k in ('subsets','with_reduced')]
    held=z['site']['scopes']['held']
    for t in [x,y]:
        misses=t['unavoidable_by_panel']
        assert len(misses)==4 and sum(misses)==94
        assert misses[0]==t['simultaneous_ceiling']>=max(held['exact_triple'])
        assert t['simultaneous_ceiling']+t['sum_attainable_without_joint']==t['sum']['exact_ceiling']
        assert 282-sum(i*v for i,v in enumerate(misses))==t['pooled']['exact_ceiling']
        for key,b in zip(('top_left','bottom_left','bottom_right','sum','pooled'),
                         [*held['views'],held['sum'],held['pooled']]):
            v=t[key]
            assert v['always_high']+v['always_low']+v['gap']+v['exact_ceiling']==v['n']
            assert v['mae_floor']==v['absolute_floor']/v['n']
            assert v['rmse_floor']==sqrt(v['squared_floor']/v['n'])
            assert y[key]['exact_ceiling']>=x[key]['exact_ceiling']>=max(b[q]['exact'] for q in ['direct','local_extension'])
            assert y[key]['absolute_floor']<=x[key]['absolute_floor']<=round(min(b[q]['mae'] for q in ['direct','local_extension'])*v['n'])
            if key=='pooled':
                continue
            u=v['changes']
            joint=u['compatible_ceiling']
            assert u['changed']+u['unchanged']==v['n']-1
            assert joint['changed_amount']<=joint['changed_direction']<=u['changed']
            assert joint['unchanged_correct']+u['spurious_minimum']==u['unchanged']
            assert joint['all_amount']<=joint['changed_amount']+joint['unchanged_correct']
            assert all(joint[i]<=u['separate_ceiling'][i] for i in joint)
            for stage in ['base_moves','new_moves']:
                a=b[stage]
                assert a['unchanged'].get('spurious_change',0)>=u['spurious_minimum']
                assert sum(a.get(n,{}).get('exact',0) for n in ['increase','decrease'])<=joint['changed_amount']


def instances(v):
    assert v['all_photos']==v['rated']+v.get('no_annotation',0)
    assert v['truth']==v['tp']+v['fn']
    assert v['submitted']==v['tp']+v['fp']
    assert v['precision']==v['tp']/v['submitted'] and v['recall']==v['tp']/v['truth']
    assert v.get('requested',0)==sum(v.get(k,0) for k in ['admitted','outside','proposal_missing_file'])
    matches=v.get('found',0)
    assert v.get('admitted',0)==matches+sum(v.get(k,0) for k in ['no_match','already_matched','competing'])
    assert v['mae']==v['abs']/v['rated'] and isclose(v['rmse'],sqrt(v['sq']/v['rated']))
    assert v['complete']<=v['exact']<=v['rated']


def public(z):
    n=0
    for first in ('full','small'):
        result=z['results']['by_input'][first]
        instances(result['all_test_photos'])
        assert z['seal']['details'][first]['photos']==result['all_test_photos']['all_photos']
        for graph in ['standard','consensus']:
            t=result[graph]
            p=t['policies']
            assert set(p)==set(MODES)
            base=p['A']['locations']
            assert sum(t['barriers']['cases'].values())==sum(t['barriers']['car'].values())==base['missed_occupied']
            assert sum(t['barriers']['cross'].values())==base['missed_occupied']
            assert sum(r['total'] for r in t['detailed_support'].values())==p['D']['photos']['requested']
            verify=z['partition']['graph_checks'][first][graph]
            c=z['cross-check']['measures'][first][graph]
            count=c['summary']
            assert count['overlap']+count['only_d']==count['overlap']+count['only_e']==p['D']['photos']['requested']
            assert c['distinct_d_e']+c['once_only_d']==c['unique']['D']
            assert c['distinct_d_e']+c['once_only_e']==c['unique']['E']
            for policy,out in p.items():
                r=out['locations']
                assigned,all_count=out['assigned'],out['all']
                n+=assigned['n']
                for key in ['photos','de_repeated']:
                    a=out[key]
                    instances(a)
                    assert a['tp']==p['A'][key]['tp']+a.get('found',0)
                    assert a['submitted']==p['A'][key]['submitted']+a.get('admitted',0)
                assert out['photos'].get('requested',0)==z['seal']['details'][first]['comparisons'][graph]['additions'][policy]
                if policy in c['unique']:
                    assert c['unique'][policy]==out['de_repeated'].get('requested',0)
                for key in ('tp','fp','fn','submitted','found','requested','rated','abs','sq'):
                    assert sum(row.get(key,0) for row in out['by_camera'])==out['photos'].get(key,0)
                for u in out['by_camera']:instances(u)
                for u in (assigned,all_count,*out['daily_assigned'],out['equal_minute']):
                    assert u['mae']==u['abs']/u['n'] and isclose(u['rmse'],sqrt(u['sq']/u['n']))
                assert assigned['n']==all_count['n']==4571
                for key in ('n','abs','signed','sq','exact'):
                    assert sum(v[key] for v in out['daily_assigned'])==assigned[key]
                assert (r['seen_on_free']+r['remaining_duplicates']-r['collapsed_different']-r['missed_occupied']
                        ==assigned['signed']==r['known_count']-r['truth'])
                assert assigned['signed']+r['unknown_only']==all_count['signed']==r['total']-r['truth']
                assert assigned['exact']>=r['exact_locations']==(
                    base['exact_locations']+assigned['list_gained']-assigned['list_lost'])
                if policy in ('C','D','E'):
                    assert verify[policy+'_extra_groups']==r['total']-base['total']
            assert p['A']['all']==p['C']['all']==p['Cpast']['all']
            a,d,e=[p[x] for x in ('A','D','E')]
            assert d['photos']['requested']==e['photos']['requested']
            assert [t['gate']['tests'][k] for k in (
                'recall','precision','exact_locations','assigned_mae','no_more_empty','no_more_collapse',
                'more_new_matches')]==[
                d['photos']['recall']>a['photos']['recall'],
                d['photos']['precision']>=a['photos']['precision'],
                d['locations']['exact_locations']>a['locations']['exact_locations'],
                d['assigned']['abs']<=a['assigned']['abs'],
                d['locations']['seen_on_free']<=a['locations']['seen_on_free'],
                d['locations']['collapsed_different']<=a['locations']['collapsed_different'],
                d['photos']['found']>e['photos']['found']]
            assert t['gate']['passed']==all(t['gate']['tests'].values())
    assert n==z['partition']['total_scored']==146272 and z['partition']['partition_match']
    return n


class Offline(HTMLParser):
    def handle_starttag(self,tag,attrs):
        assert tag not in ('img','video','object','iframe','embed','audio','picture','link','source','form')
        assert not {'src','srcset','action','data','poster'}&set(dict(attrs))
        assert 'href' not in dict(attrs) or dict(attrs)['href'].startswith('#')


def expected_files(z):
    return {'comparison.mp4','screen.json','metrics.json','index.html',*sheets(z),*DOCUMENTS,
            *(t+'.png' for t in CHARTS)}


def signature(path):
    body=path.read_bytes()
    if path.suffix not in ('.png','.mp4'):
        body=body.replace(b'\r\n',b'\n')
    return sha256(body).hexdigest()


def manifest(z):
    return ''.join(signature(ROOT/n)+'  '+n+'\n' for n in sorted(expected_files(z)))


def bundle(z):
    assert {f.name for f in ROOT.iterdir()}==expected_files(z)|{'sha256sums.txt'}
    assert (ROOT/'sha256sums.txt').read_text('utf8')==manifest(z)
    for file,expected in sheets(z).items():
        assert (ROOT/file).read_text(encoding='utf8')==expected
    assert (ROOT/'index.html').read_text(encoding='utf8')==render(z)
    html=render(z)
    assert "connect-src 'none'" in html and "default-src 'none'" in html
    assert not any(s in html.lower() for s in ['file:/','http:','https:','data:image','<img','<video','fetch('])
    parser=Offline()
    parser.feed(html)
    parser.close()
    for k in CHARTS:
        png=(ROOT/(k+'.png')).read_bytes()
        assert png[:8]==b'\x89PNG\r\n\x1a\n' and unpack('>II',png[16:24])==(1440,900)
    page=read(ROOT/'screen.json')
    assert page['network_requests']==page['errors']==0 and page['tabs']==len(CHARTS)
    assert page['checks']>=84 and len(page['screen_sizes'])>=4
    mp4=(ROOT/'comparison.mp4').read_bytes()
    assert mp4[4:8]==b'ftyp' and mp4.index(b'moov')<mp4.index(b'mdat')
    assert b'avc1' in mp4 and b'soun' not in mp4
    mov=page['video']
    assert (mov['width'],mov['height'],mov['codec_name'])==(1440,900,'h264')
    assert int(mov['nb_frames'])==float(mov['duration'])*12==648
    for doc in [*HERE.glob('*.md'),*(ROOT/f for f in DOCUMENTS)]:
        text=doc.read_text(encoding='utf8')
        for url in re.findall(r'\]\(([^ )]+)\)',text):
            if url.startswith(('https://','#')):
                continue
            f=(doc.parent/url.partition('#')[0]).resolve()
            assert f.is_relative_to(HERE.parent) and f.exists(),(doc,url)
    return len(expected_files(z))


def run():
    if not __debug__:
        raise RuntimeError('Do not turn off assertions')
    z=read(ROOT/'metrics.json')
    assert set(z)==set(INCLUDE)|{'scope'}
    assert not any(z['scope'][k] for k in ('production','manual_setup','initial_count_used','raw_frames_in_public_files'))
    assert all(z['scope'][k] is None for k in ('facility_count','physical_positions','vehicle_identity'))
    scan(z)
    verify_provenance(z)
    replay=z['replay']
    streams=[replay['site'],*(v for c in replay['public']['variants'].values() for v in c.values())]
    assert [x['groups'] for x in streams]==[94]+[4572]*4
    for r in streams:
        assert r['screen_assignments']==3*r['groups']
        assert r['policy_checks']==len(MODES)*r['groups']
        assert 0<r['call_ms'][0]<=r['call_ms'][1]<=r['call_ms'][2]
    assert replay['site']['extra']==z['local-check']['extra']
    assert replay['site']['links']==0 and not replay['operational']
    site(z)
    limits(z)
    total=public(z)
    files=bundle(z)
    print('OK:',files,'public hashes,',total,'scored combinations,',
          len(sheets(z)),'tables, source and links verified. No private inputs read.')


if __name__=='__main__':
    run()
