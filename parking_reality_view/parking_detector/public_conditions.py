"""Post-hoc, no fitting. NDISPark official source partitions and alternate EPFL support."""
from settings_local import REPORT,STORE,sha,hashes,save,np,read
from scale_freeze import verify,LOCK
from scale_predict import rows,METHODS2,files
from head_control import PANEL
from detector_score import references,references_for
from scoring import report,audit
from collections import Counter,defaultdict
from pathlib import PurePosixPath


def run():
    verify()
    arms=(*PANEL,*METHODS2)
    refs=references()
    scenes=defaultdict(list)
    groups=defaultdict(list)
    for meta,*runs in zip(read(files('public')[1]),*(rows(m,'public') for m in arms),strict=True):
        if meta['source'] not in ('ndis','epfl'):continue
        key=meta['key']
        assert all(r['key']==key for r in runs)
        for ds,cam,_,gt,*_ in references_for(meta,refs):
            if ds not in ('ndis','epfl','ndis_count_only'):continue
            cur={}
            first=None
            for m,r in zip(arms,runs,strict=True):
                a=np.asarray(r['det'][0]).reshape(-1,6)[:,:4]
                if ds=='ndis_count_only':
                    cur[m]=dict(pred=len(a),gt=int(gt))
                else:
                    cur[m],hits=audit(a,gt,meta['size'],first)
                    if m=='A':first=hits
            if ds=='epfl':
                scenes['epfl_all'].append(cur)
                scenes['epfl_positive' if len(gt)>0 else 'epfl_without_positive'].append(cur)
                groups['epfl_'+cam].append(cur)
            else:
                part=key.split('/')[0]
                scenes[{'train':'day','validation':'night','test':'night_counts'}[part]].append(cur)
                if ds=='ndis':groups['ndis_'+cam].append(cur)
    def pack(data):
        return {k:{m:report(v,m) for m in arms} for k,v in data.items()}
    scores=pack(scenes)
    by_view=pack(groups)
    assert [len(scenes[k]) for k in ('day','night','night_counts')]==[112,30,117]
    a=read(REPORT/'metrics.json')
    b=read(REPORT/'scale.json')
    for m in arms:
        ref=(a if m in PANEL else b)['public']
        for name in ['n','tp','fn','fp','joint','absolute','exact','reference','displayed','lost','gained']:
            assert scores['day'][m][name]+scores['night'][m][name]==ref['ndis'][m][name]
            assert scores['epfl_all'][m][name]==ref['epfl'][m][name]
        assert scores['night_counts'][m]['absolute']==ref['ndis_count_only'][m]['absolute']
    print(save(REPORT/'conditions.json',dict(observations=sha(LOCK),code=hashes('public_conditions.py'),
                                              totals=scores,by_view=by_view),True))


if __name__=='__main__':
    run()
