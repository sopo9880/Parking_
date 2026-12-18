# SC01 · bounded-skew snapshot
[결과](../reports/snapshot-coherence/README.md) · [시연](../reports/snapshot-coherence/SC01.mp4). 익명 패킷의 수신시각, 카메라, 촬영 타임스탬프, 불투명 토큰만으로 N/E/B/A 스냅숏을 만든다. 원본 위치나 데이터 정답 없이 사용할 수 있다. 외부 서비스가 필요 없다.
~~~python
from snap import replay
packets=[(2,0,1,614),(3,1,2,405),(4,2,1,996)]
print(dict(replay(packets,5,begin=4))[4]['B']) # ((1,614),(2,405),(1,996))
~~~
이 폴더에서 python -B -S check_bundle.py로 공개 요약·지문을 확인하고, python -B -m unittest -q와 python -B media.py check로 단위시험·완전 영상 복호화를 확인한다. NumPy, Pillow, FFmpeg가 필요하다. 원자료 있는 독립 복제에서는 [DLP](https://zenodo.org/records/10084683)의 수치 주석과 [TR01](../time_replication/README.md) 및 [DW01](../dual_witness/README.md) 획득 절차로 local-scene 캐시를 준비한다. 원본·케시·링크 지점은 배포하지 않는다. TR_CACHE, DW_CACHE를 이들 캐시 디렉터리로, SNAP_STORE를 새 비공개 폴더로 설정한다. python -B seal.py dev test june → python -B score.py dev test june → python -B distance_check.py dev test june → python -B summary.py dev test june 순서. 공개 기록이 이미 있으면 재작성하지 않고 일치 여부를 확인한다. 캐시와 수치 라이브러리 버전 차이는 임의로 통과시키지 않는다. NumPy 2.4.6/Python 3.12.10에서 측정. 연구용 스크립트이며 실제 장치 배포 설정이 아니다.
