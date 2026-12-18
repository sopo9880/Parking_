"""No images, original packets, or labels needed for the aggregate replay."""
import json,hashlib,subprocess,sys,unittest
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parents[1]/'reports'/'frame-budget'
def main():
    r=json.loads((D/'summary.json').read_text('utf8'))
    for st in ('dev','held'):
        d=json.loads((D/(st+'.json')).read_text('utf8'));seal=json.loads((D/(st+'-seal.json')).read_text('utf8'))
        for g,tab in d['groups'].items():
            for t,row in tab.items():
                eq=sum((Counter(b[t]) for b in d['blocks'][g]),Counter())
                assert all(eq[k]==v for k,v in row.items())
                assert row['images']+d['skipped'].get(g,0)==seal['frames'][g]
                assert row['tp75']<=row['tp50']<=min(row['gt'],row['pred'])
                assert row['tp75']-tab['U']['tp75']==row['gainedVsU']-row['lostVsU']
                if t!='F':
                    n=row['nonempty'];assert row['level8']+row['level16']+row['level20']==n
                    assert row['bytes']==sum(row[k]*v for k,v in zip(('level8','level16','level20'),(20,44,62)))+12*(row['raw']-n)
                    assert row['bytes']<=n*(35.2 if t.endswith('80') else 44)+12*(row['raw']-n)+1e-8
        if st=='held':
            for l,gs in [('ndis',[g for g in d['groups'] if g.startswith('NDIS')]),('cnr',[g for g in d['groups'] if g.startswith('cam')])]:
                for t,v in r['tables'][l].items():
                    c=sum((Counter(d['groups'][g][t]) for g in gs),Counter())
                    assert abs(v['f75']-200*c['tp75']/(c['gt']+c['pred']))<1e-8
                    assert c['bytes']==v['bytes']
    for row in (D/'sha256sums.txt').read_text('ascii').splitlines():
        h,p=row.split('  ');assert hashlib.sha256((D/p).read_bytes()).hexdigest()==h
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(D/'FB01.mp4'),'-f','null','-'],check=True)
    assert subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(D/'FB01.mp4')]).strip()==b'400'
    import test_fb
    assert unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_fb)).wasSuccessful()
    print('Wire accounting, ground-truth aggregates, all fingerprints, solver tests and 400 frames verified.')
if __name__=='__main__':main()
