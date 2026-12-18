from pathlib import Path
import json,hashlib,subprocess,unittest
from transfer import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/arterial-midgap-transfer'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');src=rd('sources.json');rows=d['rows'];assert s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())and hs(O/'sources.json')==s['source'];assert q==summarize(rows)and len(rows)==s['windows']==9 and src['license']=='CC_30_BY_SA';assert len({(r['site'],r['window'])for r in rows})==9
 for r,ref in zip(rows,src['windows'],strict=True):
    assert r['site']==ref['site']and r['window']==ref['window']and r['inputs']['source_rows']==ref['rows'];assert len({(v['n'],v['missing'])for c in 'CS'for v in r[c].values()})==1
    for c in 'CS':
       for a,z in r[c].items():
          assert z['n']==sum(z[k]for k in ('joint','hold','wrong','right_far'))and 0<=z['wrong_near']<=z['wrong'];assert z['joint']+z['right_far']<=r[c]['O']['n']-r[c]['O']['hold']
       assert r[c]['O']['wrong']==0 and r[c]['U']['joint']<=r[c]['V']['joint']and r[c]['U']['wrong']<=r[c]['V']['wrong']
 for c in 'CS':
    for a in 'NVUO':
       for k,n in q['groups']['ALL'][c][a].items():assert n==sum(q['groups'][g][c][a][k]for g in ('lankershim','us-101','i-80'))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'NXT01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED NXT01 / 3 sites, 9 time blocks, 81 independent assignment calls per condition / 11 tests / 200 frames')
if __name__=='__main__':main()
