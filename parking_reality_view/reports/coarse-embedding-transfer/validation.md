# 재현 범위
[RoundaboutHD, University of Bath](https://doi.org/10.15125/BATH-01574) (Lin, Lockyer, Starwit Technologies GmbH). 공식 query 자료의 1,171개 공개 JPEG 구성원만 메모리에서 CRC와 SHA를 대조해 읽었다. [CCS01](../crossview-colour-signature/validation.md)의 중간 시각 차량/카메라 대표 832장과 동일. 모든 8×6 입력의 48개 RGB값을 앞선 기록과 대조했다. 공식 test gallery 전체가 아니라 같은 공식 query 집합 안의 타 카메라를 후보로 삼은 별도 실험이다.
 
[torchvision ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) ImageNet-1K 분류기에서 마지막 층만 제거했다. 가중치 지문은 `seal.json` 참조. 별도 설치·다운로드·미세조정·외부 추론 없음. 중앙 영역을 8×6 또는 32×24로 먼저 축소한 후 224 정사각형으로 보간, RGB 정규화, 512차원 단위 벡터의 코사인 거리. G는 회색 복제, C는 RGB다. 실제 감지기에서 차량 크롭을 얻은 것이 아니고 드문 차종·유사 배경·여러 카메라가 관련될 수 있으므로 일반 차량 재식별 성능으로 보지 않는다.
 
로컬 2스레드 CPU에서 대표 832장의 준비된 격자를 특징으로 바꾸는 구간만 L 17.05초, G 17.84초, C 17.59초였다(1회 실행, 네트워크·JPEG 디코딩·후보 정렬 제외). 세 CCTV 종단 지연이나 하드웨어 속도 보장이 아니다. 동일 각 방향의 질의/갤러리와 최초 정답 위치를 각각 두 방법으로 검산하고 이전 평균색 전체 순위 히스토그램까지 대조했다. 프레임·판독별 원 자료를 공개하지 않는다.
 
재현: 기존 공개자료 캐시·공개 가중치가 있는 PC에서 `python -B parking_reality_view/coarse_embedding_transfer/run.py prepare`, `freeze`, `score` 순서. 서버에 무엇도 올리지 않으며 공식 배포처의 공개 자료를 받기만 한다. 저장소만 있는 경우 `python -B parking_reality_view/coarse_embedding_transfer/verify.py`(NumPy, Pillow, ffprobe)로 12개 방향별 분모·순위·검산과 9개 단위시험, 합성 200프레임 확인.
