"""Build pairs before opening any test annotations; group by actual camera/date."""
import argparse
from collections import Counter, defaultdict
import json
import tarfile
import cv2
from common import (PK,CNR,LAB,META,require,sig,sha,save,code,image,sample,group,fixed,chain,
                    load_split,read)

PK_HASH = {
    'pucpr':'1a08a39c53e2c8eed19a54edd4e2d91135e8632e859786b5c26b829774127f4c',
    'ufpr04':'6a3831bb5af85685942cd4a018e3dcef1ccca2043f870f8f7d6f2b571308e977',
    'ufpr05':'7cc6a531574713226c71f4ed73a92b740ce051d78268e66c8a40b14e20478dee'}
META_SIG='91fbe734f6715a83ee3e0ab7b342bbd0b0fd9f916474655acaedaea74df2ab06'


def archive(cam):
    require(cam in (*PK,*CNR), 'camera')
    return META/'annotations/original/cars'/('PKLot' if cam in PK else 'CNRPark-EXT')/(cam+'_cars.tar.xz')


def signatures():
    checks = {c:sha(archive(c)) for c in (*PK,*CNR)}
    require(chain(checks[c] for c in (*CNR,'ufpr05'))==META_SIG, 'CNR source')
    require(all(checks[c]==h for c,h in PK_HASH.items()), 'PKLot source')
    return checks


def raw(cam):
    with tarfile.open(archive(cam)) as tf:
        member, = [m for m in tf if m.isfile() and m.name.endswith('.json')]
        return tf.extractfile(member).read().decode('utf-8')


def images(txt):
    start = txt.index('[',txt.index('"images"'))
    return json.JSONDecoder().raw_decode(txt,start)[0]


def info(cam):
    arr = []
    for r in images(raw(cam)):
        h,m,s = r['time']
        day = '-'.join(str(v).zfill(2) for v in r['date'])
        arr.append(dict(uid=r['id'],cam=cam,day=day,sec=h*3600+m*60+s,
                        path=r['file_name'],size=[r['width'],r['height']]))
    return sorted(arr,key=lambda r:(r['day'],r['sec'],r['uid']))


def pairs(data, gaps):
    out = []
    for j,y in enumerate(data):
        for k in gaps:
            if j<k:
                continue
            x = data[j-k]
            if x['day']==y['day'] and x['cam']==y['cam'] and 0<y['sec']-x['sec']<=1860:
                out.append((x['uid'],y['uid']))
    return out


def roster():
    checks = signatures()
    rows, prior = {}, set()
    splits = {s:[] for s in ('train','dev','test')}
    note = {}
    for cam in (*PK,*CNR):
        frames = info(cam)
        dates = sorted({r['day'] for r in frames})
        date_no = {d:i for i,d in enumerate(dates)}
        cut = len(dates)*4//5
        for r in frames:
            require(r['uid'] not in rows, 'duplicate uid')
            rows[r['uid']] = r
        raw_pairs = pairs(frames,[1])
        if cam in ('pucpr','ufpr04'):
            tr = [r for r in frames if 2<=date_no[r['day']]<cut]
            splits['train'].extend(sample(pairs(tr,[1,3,6]),384))
            splits['dev'].extend(pairs([r for r in frames if date_no[r['day']]<2],[1]))
            pool = [r for r in frames if date_no[r['day']]>=cut]
            prior.update(r['uid'] for r in sample(pool,64))
            prior.update(r['uid'] for r in sample([r for r in frames if date_no[r['day']]<cut],384))
        elif cam in CNR:
            # VM01 used the last eight global dates. Some cameras missed whole days.
            all_dates = sorted({p.stem.split('_')[0] for p in (META/'CNRPark-EXT').glob('camera*/*/*/*.jpg')})
            require(len(all_dates)==23,'CNR calendar')
            old_days = set(all_dates[-8:])
            prior.update(r['uid'] for r in frames if r['day'] in old_days)
            pool = [r for r in frames if date_no[r['day']]>=2 and r['day'] not in old_days]
        else:
            pool = [r for r in frames if date_no[r['day']]>=2]
        if cam in PK:
            prior.update(r['uid'] for r in sample(frames,256))
        eligible = pairs(pool,[1])
        keep = [(u,v) for u,v in eligible if u not in prior and v not in prior]
        require(set(keep).issubset(raw_pairs),'bridged gap')
        splits['test'].extend(keep)
        note[cam] = dict(images=len(frames),dates=len(dates),eligible=len(eligible),test=len(keep),
                         excluded=len(eligible)-len(keep),test_days=len({rows[v]['day'] for u,v in keep}))
        print(cam,note[cam],flush=True)
    sets = {s:{k for p in seq for k in p} for s,seq in splits.items()}
    union = set().union(*sets.values())
    require(len(union)==sum(map(len,sets.values())), 'split leak')
    require(not (sets['test']&prior), 'old frame')
    info_by_uid = {}
    digests = Counter()
    old_raw, old_pix = set(),set()
    for i,k in enumerate(sorted(union|prior)):
        r = rows[k]
        b,x = image(r)
        a,p = sig(b),sig(x)
        if k in prior:
            old_raw.add(a)
            old_pix.add(p)
        if k in union:
            digests[a] += 1
            digests[p] += 1
            info_by_uid[str(k)] = dict(r,sha=a,pixel=p)
        if (i+1)%1500==0:
            print('checked',i+1,flush=True)
    require(max(digests.values())==1, 'duplicate selected bytes or pixels')
    require(not any(info_by_uid[str(k)]['sha'] in old_raw or info_by_uid[str(k)]['pixel'] in old_pix
                    for k in sets['test']), 'prior sample duplicates test')
    summary = {s:dict(pairs=len(seq),images=len(sets[s]),by_source=dict(Counter(
        group(rows[v]['cam']) for u,v in seq))) for s,seq in splits.items()}
    proof = save(LAB/'roster-private.json',dict(frames=info_by_uid,**splits))
    save(LAB/'split.json',dict(code=code(('common.py','inputs.py','PROTOCOL_ko.md')),roster=proof,
          hash=checks,splits=summary,cameras=note,prior=len(prior),overlap=0),True)
    print('sealed',summary,proof,flush=True)


def records(txt, wanted):
    k = txt.index('[',txt.index('"annotations"'))+1
    decoder = json.JSONDecoder()
    while True:
        while txt[k] in ' \n\r\t,':
            k+=1
        if txt[k]==']':
            return
        entry,k = decoder.raw_decode(txt,k)
        if entry['image_id'] in wanted:
            yield entry


def materialize(phase):
    """Only extract requested split labels. All archives contain image+annotation arrays."""
    data = load_split()
    if phase=='test':
        from predict import verify
        verify('test')
    require(phase in ('train','dev','test'), 'split')
    checks = signatures()
    require(checks==read(LAB/'split.json')['hash'], 'archive changed')
    buckets = defaultdict(set)
    for pair in data[phase]:
        for k in pair:
            buckets[data['frames'][str(k)]['cam']].add(k)
    out = {}
    for cam,chosen in buckets.items():
        txt = raw(cam)
        for r in images(txt):
            if r['id'] in chosen:
                out[str(r['id'])] = dict(zone=r['annotationsRectangle'],cars=[])
        for a in records(txt,chosen):
            require(a['category_id']==1 and not a['iscrowd'] and min(a['bbox'][2:])>0, 'annotation')
            out[str(a['image_id'])]['cars'].append([*a['bbox'],a.get('car_id'),a['area']])
        del txt
    require(len(out)==sum(map(len,buckets.values())), 'coverage')
    digest = save(LAB/(phase+'-labels-private.json'),out)
    print('materialized',phase,len(out),sum(len(v['cars']) for v in out.values()),digest,flush=True)
    return out


if __name__=='__main__':
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('step',choices=['split','train','dev','test'])
    step = parser.parse_args().step
    if step=='split':
        roster()
    else:
        materialize(step)
