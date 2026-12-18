# CT01 · time interval from bracketing exchange
[결과](../reports/clock-brackets/README.md) · [시연](../reports/clock-brackets/CT01.mp4).
SC01의 동시성 반례를 다루는 연구용 판정기다. 동기화 서비스를 설치하지 않는다. 핵심 brackets.py는 표준 라이브러리만 쓴다. 순번은 같은 장치 안의 선후만 비교한다.

~~~python
from brackets import probe_bounds, envelope, select
# 1단위 20ms. 요청 송신 30, 상대 응답 시각 12, 도착 39.
print(probe_bounds((30,12,39))) # (-27,-18); 지연 대칭 가정 없음
print(envelope(3,[(1,-2,1),(4,38,41)])) # (-2,41); 급변 전후라 좁힐 수 없음
print(select([[(3,3,20)],[(8,8,10)],[(13,13,97)]],18)) # (20,10,97)
~~~

각 확인의 오프셋 범위는 [c−R,c−S]. 같은 영상 패킷보다 앞선 확인과 뒤의 확인 구간을 모두 둘러싼 범위는 그 사이 오프셋이 단조일 때 유효하다. 각 선후쌍 범위의 교집합을 쓴다. 파일 안의 envelope는 이를 닫힌 식으로 계산한다. 보정 촬영시각 범위가 [lᵢ,uᵢ]인 세 프레임을 고를 때 max(uᵢ)−min(lᵢ)≤10이고 모든 범위가 최근 80단위 이내여야 한다. '신뢰 구간 95%'가 아니라 물리적 이동 시간에 대한 조건부 구간이다. 로컬 카메라의 영상·시각 응답에 동일 장치 순번이 필요하다. 숨어 있는 임의의 여러 번 점프나 카메라 자체의 거짓 타임스탬프에는 보장이 없다.

### 검증 및 재현
이 폴더에서 python -B -S check_bundle.py, python -B -m unittest -q, python -B media.py check. 공개 원장만으로 요약과 지문을 재검산하며 별도 원자료를 요구하지 않는다. 시험이 사용하는 NumPy/Pillow와 FFmpeg가 필요하다. 원자료 재현은 [SC01](../snapshot_coherence/README.md)의 필수 캐시 및 TR_CACHE, DW_CACHE를 지정하고, SNAP_STORE에 비공개 새 폴더를 설정한다. python -B fixture.py dev test june → python -B score.py dev test june → python -B post.py dev test june → python -B summary.py dev test june. 공개 지문이 다르면 이미 생성된 지문을 바꾸지 않는다. 원자료는 [DLP 수치 주석](https://zenodo.org/records/10084683)을 쓴다. 자료 출처의 원본, 원본 차량번호·카메라 위치·장치 고유 식별자·가중치는 포함하지 않는다. NumPy 2.4.6, Python 3.12.10.
