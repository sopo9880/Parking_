"""Inventory frozen at review; live remote branch tips + local refs + independently maintained weekly index. No private data ingested."""
from pathlib import Path
import subprocess as sp,csv,io,json,hashlib,re,os
from collections import Counter
P=Path(__file__).resolve().parent;ROOT=P.parent.parent;O=P.parent/'reports'/'integrated-observer';O.mkdir(exist_ok=True)
def git(*a):return sp.check_output(['git','-C',str(ROOT),*a]).decode('utf8','replace').splitlines()
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def local():return {n:s for n,s in (x.split() for x in git('for-each-ref','--format=%(refname:short) %(objectname)','refs/heads'))}
def remote():return {n.removeprefix('refs/heads/'):s for s,n in (x.split() for x in git('ls-remote','--heads','origin'))}
N='research/parking-integrated-observer'
fields=['차량 인식·형태','단일 화면 추적','존재 기억','행동·상태','구조 발견','공간 표현','다중 카메라 관계','차량 재식별','통합 상태','시스템 최적화']
terms={1:'mask contour detector detection pixel segmentation resolution zoom crop shape silhouette lowlight backbone instance readback read-back 차량인식 검출 윤곽 마스크'.split(),2:'track association crossing fragment midgap tracker trajectory gap motion-association 추적 단절 오연결'.split(),3:'memory persistence backward dwell occlusion missing presence recovery 정차 기억 가림 복구'.split(),4:'turn motion behavior passage arrival onset change-direction event release stop /exit 행동 정차 움직임 통과'.split(),5:'bay aisle landmark row pole road curb layout pavement footprint paint boundary repeated structure 주차면 통행로 도로'.split(),6:'map metric scale depth axis projection geometry registration grid floor shift 공간 방향 지도 좌표'.split(),7:'camera clock overlap coherence alignment triplet temporal-overlap synchrony simultane time-replication 다중 시차 동시'.split(),8:'handoff crossview cross-view assignment reident witness gallery duplicate identity signature enrollment 동일성 인계 재식별'.split(),9:'state count evidence human vacancy occupancy hypothesis bands ledger validation parking-reality-view 관측 점유 대수 수량'.split(),10:'readback read-back batch budget cpu queue freshness age stream latency throughput pixel-transfer memory-opt 처리시간 지연 메모리'.split()}
chosen={
'sparse-readback':(10,'adopt-component','6/6; 2,292/2,292 bit-identical masks; only sparse readback, no count logic.'),
'vehicle-masks':(1,'adopt-baseline','Fixed Y baseline only: 669/669 Y masks reproduced in runtime subset. Enhanced masks improved adjacent pairs, not overall superiority.'),
'aisle-count':(2,'adopt-component','Geometric match primitive only; automatic historical change 0/14 and 0/6, no count/event policy selected.'),
'snapshot-coherence':(7,'adopt-component','Exact common presentation stamp selector E only; 21,360 simulated queries; physical synchronization not established.'),
'aisle-traces':(5,'conditional','7 public clips: lane hits 8,482→7,447, bay intrusions 48→15. Metric T not transplanted to uncalibrated CCTV; through evidence only an experimental proxy.'),
'observation-map':(6,'conditional','3/5. Use image-grid representation only, not occupancy or a learned map rule.'),
'consensus-memory':(3,'held','Count error 217→172, reviewed occupied locations 39/45 unchanged; do not add memory to count.'),
'stop-reference':(4,'conditional','2,210,427 public ticks, 98.07% stopped-tick agreement but 1,165 versus 506 events. Parking events not inferred.'),
'assignment-bounds':(8,'disabled','Field cross-camera association unverified; no unique vehicle count or identity handoff.'),
'patch-veto':(9,'rejected','Bottom-view false changes 84→91; genuine signed changes 15→14/31. No count veto.'),
'triwindow-witness':(9,'rejected','False changes 122→151, signed hits 15→8/31. No count postprocessing.'),
'motion-association':(2,'conditional','On three selected field cases wrong links 53→0, 34 valid preserved. No ground-truth coverage for all field identities.'),
'time-replication':(7,'conditional','Public synthetic evidence: false approvals 76→0; 42/48 normal cases. No inference of site sync.'),
'frame-freshness':(10,'conditional','250/300 frozen variants; below 90% criterion. Nominal source PTS is not physical freshness.'),
'local-mask-overlap':(10,'conditional','294/294 pairs matched; only needed with mask comparison; no duplicate pruning.'),
'integrated-readback':(10,'conditional','2,700/2,700 identical outputs; aggregate median gain 14.95% fell below 20%.'),
'landmark-interval':(5,'unpublished','Unfinished local LMI01; 8 untracked files. No result used.')}
def catalog():
    loc=local();rem=remote();loc.pop(N,None);rem.pop(N,None)
    weekpath=Path(os.environ.get('IEO_WEEK_INDEX',Path.home()/'.codex/visualizations/2026/12/19/parking-github-week-1053/parking-week-index.csv'))
    week={r[3]:r for r in list(csv.reader(io.StringIO(weekpath.read_text(encoding='utf-8-sig'))))[1:]}
    pubdirs=list((P.parent/'reports').glob('*/README.md'));dirpaths={r.parent.name:r.relative_to(ROOT).as_posix() for r in pubdirs}
    cat=sp.Popen(['git','-C',str(ROOT),'cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
    def blob(spec):
        cat.stdin.write((spec+'\n').encode('utf8'));cat.stdin.flush();line=cat.stdout.readline().split()
        if len(line)!=3:return None
        b=cat.stdout.read(int(line[2]));cat.stdout.read(1);return b
    rows=[]
    for n in sorted(set(loc)|set(rem)|set(week)):
        sha=rem.get(n) or loc.get(n);wr=week.get(n);id=n.split('/')[-1].removeprefix('parking-')
        options=[wr[9] if wr else '',dirpaths.get(id,''),dirpaths.get('parking-'+id,''),f'parking_reality_view/reports/{id}/README.md',f'parking_reality_view/reports/parking-{id}/README.md']
        report='';b=None
        for q in dict.fromkeys(filter(None,options)):
            b=blob(sha+':'+q)
            if b is not None:report=q;break
        if not report:
            alt=[]
            if id.startswith('reality-view-'):alt.append('parking_reality_view/study'+id.split('-')[-1]+'/README.md')
            if id=='landmark-interval':alt+=['parking_reality_view/landmark_interval/PROTOCOL_ko.md']
            if id=='vehicle-passages':alt+=['parking_reality_view/vehicle_passages/README.md','parking_reality_view/reports/vehicle-passages/REPORT_ko.md']
            if id=='report-archive':alt+=['paper/research-reports/README.md']
            if id=='reality-view-77':alt+=['parking_reality_view/README.md']
            for q in alt:
                b=blob(sha+':'+q)
                if b is not None:report=q;break
        if not report and n!='main':
            changed=git('show','--first-parent','--pretty=format:','--name-only',sha)
            for q in changed:
                if '/reports/' in q and q.lower().endswith('/readme.md'):
                    b=blob(sha+':'+q);report=q;break
        body=(b or b'').decode('utf-8-sig','replace');title=next((v.strip('# *') for v in body.splitlines() if v.strip()),wr[2] if wr else id)
        # Public branch title + report title determine provisional indexing; never scores alone for adoption.
        scores={f:sum(4*int(s in id)+int(s in title) for s in words) for f,words in terms.items()}
        order=sorted(scores,key=lambda x:-scores[x]);f=order[0] if scores[order[0]] else 9
        if id in chosen:f,decision,reason=chosen[id]
        elif n=='main':f,decision,reason=9,'protected','Production reference, not a candidate.'
        else:decision,reason='inventory-only','Outside the selected interfaces or without demonstrated transfer. See source; not a finding that the study itself failed.'
        numeric=re.search(r'(?:사전|공통|주)\s*(?:판정|기준|조건)?[^\n.]{0,45}?(\d{1,2}\s*/\s*\d{1,2})(?!\d)',body[:3000])
        evidence='';vproof=''
        if report:
            par=report.rsplit('/',1)[0];m=blob(sha+':'+par+'/sha256sums.txt')
            if m:
                for l in m.decode('utf8','replace').splitlines():
                    p=l.strip().split(None,1)
                    if len(p)==2 and p[1].strip().lstrip('*') in (report,'README.md'):
                        evidence='matched' if hashlib.sha256(b).hexdigest()==p[0] else 'line-endings-or-difference';break
            for v in ('validation.md','audit.json','REPORT_ko.md','journal.md'):
                if blob(sha+':'+par+'/'+v):vproof=par+'/'+v;break
        rows.append(dict(branch=n,source_tip=sha,scope='both' if n in rem and n in loc else 'remote' if n in rem else 'local',local_matches_remote=(loc[n]==rem[n]) if n in loc and n in rem else None,weekly=n in week,weekly_tip_matches=(sha==wr[4]) if wr else None,field=f,secondary_fields=[x for x in order if x!=f and scores[x]>0][:2],status=decision,reason=reason,report=report or None,report_sha256=hashlib.sha256(b).hexdigest() if b else None,previous_manifest=evidence or 'not-verified',previous_validation=vproof or None,reported_ratio_hint=numeric.group(1) if numeric else None))
    cat.stdin.close();cat.wait();save('selection-matrix.json',dict(base='685424f',weekly_rows=len(week),local_before=len(loc),remote_before=len(rem),field_names=fields,rows=rows))
    print(len(rows),len(week),len(loc),len(rem),sum(not r['report'] for r in rows))
if __name__=='__main__':catalog()

