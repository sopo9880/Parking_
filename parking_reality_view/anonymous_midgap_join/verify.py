from pathlib import Path
import json,hashlib,subprocess,unittest
from join import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/anonymous-midgap-join'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');rows=d['rows'];assert q==summ(rows)and s['code']==d['code'] and all(hs(P/n)==h for n,h in s['code'].items());assert len(rows)==s['evaluation']==12 and sum(r['period']=='AM'for r in rows)==6
 for r in rows:
    assert len({(z['n'],z['missing'])for c in 'CS'for z in r[c].values()})==1
    for c in 'CS':
       ans=r[c];assert ans['O']['wrong']==0;assert ans['V']['wrong']>=ans['U']['wrong']and ans['V']['joint']>=ans['U']['joint']and ans['V']['right_far']>=ans['U']['right_far']
       for a,z in ans.items():assert z['joint']==z['n']-z['wrong']-z['right_far']-z['hold'] and z['joint']+z['right_far']<=ans['O']['n']-ans['O']['hold']
 for c in 'CS':
    for a in ARMS:
       for k,n in q['all'][c][a].items():assert n==int(np.sum([r[c][a][k]for r in rows]))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'AMJ01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED AMJ01 / 12 clips in two conditions, mutually exclusive outcomes / 11 tests / 200 frames')
if __name__=='__main__':main()
