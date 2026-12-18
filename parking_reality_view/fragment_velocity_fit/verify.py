import json,unittest,subprocess,hashlib
from pathlib import Path
from fit import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/fragment-velocity-fit'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();src=rd('sources.json');s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert q==summary(d['rows'])and d['code']==s['code']and all(hs(P/n)==h for n,h in s['code'].items())and hs(O/'sources.json')==s['source']and len(d['rows'])==len(src['windows'])==9
 for r,f in zip(d['rows'],src['windows'],strict=True):
    assert(r['site'],r['window'],r['inputs']['rows'])==(f['site'],f['window'],f['rows']);assert len({(z['n'],z['missing'])for c in 'CWD'for z in r[c].values()})==1;assert r['W']['OB']['hold']==r['D']['OF']['hold']
    for c in 'CWD':
       for arm,z in r[c].items():assert z['n']==z['joint']+z['right_far']+z['wrong']+z['hold'] and z['joint']+z['right_far']<=r[c]['OB']['n']-r[c]['OB']['hold']
       assert all(r[c][a]['wrong']==0 and r[c][a]['hold']==r[c]['OB']['hold']for a in ('OB','OR','OF'))
 for c in 'CWD':
    for a in ARM:
       for k,n in q['groups']['ALL'][c][a].items():assert n==sum(q['groups'][g][c][a][k]for g in ('lankershim','us-101','i-80'))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'FVF01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED FVF01 / new 9 time blocks, three conditions, six arms / 11 tests / 200 frames')
if __name__=='__main__':main()
