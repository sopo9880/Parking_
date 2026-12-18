"""Draw a wholly synthetic clock example; no vehicle image or source record."""
import importlib.util,sys
from fixture import *
from brackets import envelope
spec=importlib.util.spec_from_file_location('sc_media',(ROOT/'snapshot_coherence'/'media.py'))
video=importlib.util.module_from_spec(spec);spec.loader.exec_module(video)
def example():
    def frame(i):
        im=video.start();g=video.ImageDraw.Draw(im)
        text=lambda xy,t,s=16,col=video.WHITE:video.txt(g,xy,t,s,col)
        seg=i//135;pos=(i%135)/135
        text((24,12),'CT01   |   시계를 한 점이 아니라 구간으로 보기',24)
        titles=['01   왕복 확인 신호로 좁힌 구간','02   돌아오는 길이 막히면 판단 보류','03   확인 사이에 시계가 갔다 돌아오면']
        text((24,55),titles[seg],20,video.COL[seg])
        # explicit before/after bounds, not q or sample output from a camera.
        probes=[[(1,-2,2),(5,-2,2)],[(1,-21,2),(5,-21,2)],[(1,-2,2),(5,-2,2)]][seg]
        q=95;s=55.0;lo,hi=envelope(3,probes);left=s-hi;right=s-lo
        bounds=[(53,57),(left,right),(53,57)]
        real=[55,95 if seg==2 else 55,55]
        for c in range(3):
            y=116+60*c;text((25,y+2),f'카메라 {c+1}',16,video.COL[c]);g.line((180,y+14,743,y+14),fill='#496577',width=2)
            px=lambda t:int(202+(t-40)*9)
            a,b=bounds[c]
            g.rounded_rectangle((px(a),y+6,px(b),y+23),4,fill=video.COL[c])
            # Reveal scorer-only true capture marker in the latter part of each scene.
            if pos>.38:g.ellipse((px(real[c])-5,y+7,px(real[c])+5,y+18),fill='#fe5353')
        text((25,296),'색 막대: 추정 가능한 촬영시각      빨간 점: 시연에서만 아는 실제 촬영시각',15)
        worst=max(b for _,b in bounds)-min(a for a,_ in bounds)
        text((25,334),f'예측 최대 시차 {worst*20}ms    |    허용 200ms    |    '+('승인' if worst<=10 else '보류'),20,video.COL[seg])
        text((25,375),['세 구간 전체가 가깝고 참 시각도 안에 있습니다.','왕복 지연의 비대칭 때문에 한 화면의 시각이 덜 확실합니다.','오프셋 원복을 관찰하지 못합니다. 승인하더라도 실제 동시는 아닙니다.'][seg],16)
        text((25,416),'합성 원리 설명 · 실제 장치나 주차장 영상 아님',13,video.GRAY)
        return im
    return frame
if __name__=='__main__':
    file=OUT/'CT01.mp4'
    if sys.argv[1]=='render':
        fr=example();fr(355).save(OUT/'CT01.png');video.encode(file,fr)
    video.verify(file)
