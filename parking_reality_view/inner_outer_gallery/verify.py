from pathlib import Path
import json,hashlib,unittest,subprocess
from audit import rebuild
P=Path(__file__).resolve().parent;O=P.parent/'reports/inner-outer-gallery'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();s=rd('seal.json');v=rd('summary.json');t,p=rebuild(rd('cross_table.json'));assert (t,p)==(v['by_query_camera'],v['paired_eligible_top5'])
 assert all(hs(P/n)==h for n,h in s['code'].items())and 0<s['bytes']<48_000_000;z=t['all'];I,O2,F,A=(z[k]for k in 'IOFA');e=I['eligible'];assert I['n']==3*s['photos']['Q']and 0<e<I['n']and sum(p.values())==e and I['top5']-O2['top5']==p['I_only']-p['O_only']
 assert v['gates']==[(I['top1']-O2['top1'])*100>5*e,(I['top5']-O2['top5'])*100>5*e,100*I['top5']>=95*F['top5'],I['top5']>A['top5'],sum(t[k]['I']['top5']>=t[k]['O']['top5']for k in ['1','2','3','4']if t[k]['I']['eligible'])>=3,not I['absent_answers']]
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'IOG01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED IOG01 / cross-camera only / independent aggregate rebuild / 9 tests / decoded 200 frames')
if __name__=='__main__':main()

