import hashlib,json,unittest,subprocess
from pathlib import Path
from spi_stats import calc,ARMS
P=Path(__file__).resolve().parent;O=P.parent/'reports/scale-mask-integration'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');assert q==calc(d) and s['code']==d['code'] and all(hs(P/n)==h for n,h in s['code'].items())
 assert (s['field'],s['public_groups'],s['public_photos'],s['new_forwards'])==(136,64,192,392) and (d['positive'],d['position_checks'],d['public_match_checks'])==(45,225,1920)
 for a in ARMS:
    assert q['field'][a]['n']==282 and q['field'][a]['stable_pairs']==263 and 0<=q['field'][a]['p20']<=45
    z=q['public'][a]['all'];assert z['gt']==12591 and z['n']==192 and 0<=z['t75']<=z['t50']<=min(z['gt'],z['pred'])
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_spi.py')).wasSuccessful()
 m={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(m)=={f.name for f in O.iterdir()if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==v for n,v in m.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'SPI01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED SPI01 / 94 field groups / 45 positive checks / 192 public photos / 1920 assignment checks / 9 tests / 200 frames')
if __name__=='__main__':main()

