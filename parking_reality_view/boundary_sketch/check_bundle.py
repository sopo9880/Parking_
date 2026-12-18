"""Offline read-only release check after copying or cloning the repository."""
from pathlib import Path
import json,hashlib,unittest,subprocess
D=Path(__file__).resolve().parents[1]/'reports'/'boundary-sketch'
def main():
    r=json.loads((D/'summary.json').read_text('utf8'));dev=json.loads((D/'dev.json').read_text('utf8'));test=json.loads((D/'test.json').read_text('utf8'))
    assert sum(d['checked'] for d in (dev,test))==r['decoder_checks']
    for d in (dev,test):
        assert sum(v['all']['A']['n'] for v in d['groups'].values())*5==d['checked']
        for v in d['groups'].values():
            for z in v.values():
                assert z['A']['iq']>=max(z[t]['iq'] for t in 'GHV')
                assert z['A']['bytes']==z['A']['n']*62 and z['L']['iq']==z['L']['n']*1000000
    cams=[v['all'] for k,v in test['groups'].items() if k.startswith('cam')]
    for t in 'GHVLAB':
        val=sum(c[t]['iq']/c[t]['n']/10000 for c in cams)/len(cams)
        assert abs(val-r['macro'][t][0])<.000001
    assert [x>=y for x,y in zip(r['metrics'],r['thresholds'])]==r['passed']
    for row in (D/'sha256sums.txt').read_text('ascii').splitlines():
        h,name=row.split('  ');assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(D/'BS01.mp4'),'-f','null','-'],check=True)
    frames=subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(D/'BS01.mp4')]).strip()
    assert frames==b'400',frames
    import test_bs
    assert unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_bs)).wasSuccessful()
    print('Aggregate replay, report checksums, decoder tests and all 400 frames verified.')
if __name__=='__main__':main()
