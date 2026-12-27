# DSA01 · 재현과 자료 범위

[결과](README.md) · [본편 규약](../../distinct_support/protocol.md) · [시간 대조 규약](../../distinct_support/checks_plan.md) · [별도 보조 검사](../../distinct_support/supplement.md) · [코드](../../distinct_support)

## 공개 자료만으로 검사

저장소 루트에서 Python 3.12를 사용한다. ffprobe가 PATH에 있어야 한다. 아래 명령은 가중치나 현장 자료를 열지 않는다.

~~~powershell
$P = "parking_reality_view/distinct_support"
python -B "$P/release_dsa.py"
~~~

코드와 결과물의 SHA-256, 집계 원장 연결, CSV와 JSON 일치, 그림 크기, MP4 코덱과 프레임 수를 확인한다. 공개된 집계가 모든 현장 판정의 정답이라는 의미는 없다.

## 승인된 연구 PC에서의 재현

[IVE01](../instance-evidence/validation.md) 및 [PDG01](../proposal-diagnosis/reproduction.md)의 동일한 보관본을 사용한다. 과거의 실행 시각과 실행 환경이 포함된 봉인 해시가 같아야 한다. 공개 저장소에는 현장 영상·마스크·후보·시간별 기록, 가중치, 공개 자료 복제본을 넣지 않았다. 새 작업 트리에서 기존 프로그램 경로가 바뀌지 않도록 한다. 완성한 로컬 봉인을 덮어쓰지 않는다. 모든 단계에서 이전 명령의 종료 코드가 0인지 확인한다.

~~~powershell
$P = "parking_reality_view/distinct_support"
python -B -m unittest discover -s $P -p "test_*.py"
python -B -u "$P/extract.py"
python -B -u "$P/measure_dsa.py"
python -B -u "$P/verify_dsa.py"
python -B -u "$P/extend.py"
python -B -u "$P/score_extended.py"
python -B "$P/context_audit.py"
python -B "$P/figures.py"
python -B "$P/release_dsa.py" --seal
python -B "$P/release_dsa.py"
~~~

- 본편은 Windows 로컬 앱 데이터의 ParkingDistinctSupportDSA01에 보관한다. 검출 출력과 마스크 캐시를 시간순으로 읽는다. 단위시험은 인공 이진 배열만 쓴다. extract.py는 원본 사진을 열지 않고 본편 봉인을 작성한다. dsa01.json이 이미 있으면 이 단계를 건너뛴다. measure_dsa.py 이후에만 원래 잠긴 예측과 공공 주석을 대조한다.
- verify_dsa.py는 압축 배열을 비트 단위로 다시 읽고 사각형 안에서 픽셀을 직접 세며 누적합으로 3×3 이웃을 검산한다. 과거와 미래 관측도 다른 구현으로 읽는다. 모든 예측에 대한 공간·시간 검사와 공개 평가 영역 안의 주석 대조는 분모가 다르다.
- DSA01-S는 별도 GPU 실행이다. extend.py는 extra 아래에 선택된 패널별 체크포인트를 쓰고 완료 파일이 있으면 덮어쓰지 않는다. 중단 시 같은 코드를 실행하면 설정과 픽셀 해시가 일치하는 결과를 읽는다. extra/seal.json이 있으면 score_extended.py부터 진행한다. 공개 주차장 사진에서 보조 검출 모델을 다시 실행하지 않는다.
- 실제 GPU 실행은 PDG01의 로컬 FP32 Mask R-CNN ResNet50 FPN v2 긴 변 1536, 단일 패널, 공개 COCO 가중치, 0.25 초과, 클래스별 NMS IoU 0.60을 그대로 쓴다. 위치를 제공한 분할과 점수를 사용하지 않는다. 원래 실행 함수의 조건부 출력도 계산되지만 이번 검사 입력에는 자체 검출만 남긴다. 도표와 영상은 JSON 집계와 Windows 맑은 고딕, Pillow, FFmpeg만 사용한다.
- 주 실행의 코드·입력 해시는 metrics.json 안의 packet과 seal에, 보조 검사의 실행 환경·가중치 및 결과 해시는 supplement.json 안의 plan과 packet에 있다. 실행 시간과 메모리는 매번 달라질 수 있다. 원본 봉인을 가진 PC에서 재현할 때도 연구용 사본의 결과 디렉터리에만 쓴다.
- context_audit.py는 [보조 검사](supplement.json)의 채점 이후 [주변 관측 근거](context.json)를 확인한다. 기존 V의 해당 위치에 대한 이전·이후 관측과 T의 후보 탈락 분기를 조사한다. 시점, 위치, 증감 및 과거 정답은 새 모델에 전달하지 않는다.

## 표를 읽는 법

| 자료 | 단위와 해석 |
|---|---|
| [field.csv](field.csv) | 화면별 old는 이전 연구의 의심 부분집합, A_hot은 마스크 IoU 0.60 초과 전체, B_high는 추가 검출과 기존 마스크가 0.50 이상 겹친 사례다. S는 마스크로 분리한 추가 검출 전체다. 같은 대상을 다른 질문에서 다시 볼 수 있다. |
| [sight.csv](sight.csv) | TWW01이 제안한 좌상 두 위치의 시점별 대응 횟수다. grid는 10초 기준 표본, between은 중간 2 Hz 관측이다. |
| [public.csv](public.csv) | A는 모든 기존 경쟁 쌍이며 A_hot과 A_other를 합한 값이다. two는 두 참조를 설명할 수 있는 쌍, shared는 그 외에 같은 마스크 주석 하나에 대응한 쌍이다. other에는 미대응과 한 쪽만 대응한 경우가 있다. |
| [supplement.csv](supplement.csv) | 보조 검출 결과를 합한 전체 후보 표다. direct는 독립 출력과 단순 일대일 겹침, separate는 보조 모델도 기존 차체와 분리된 추가로 제안한 경우다. 별도로 매칭하며 각 후보의 지지 여부가 바뀔 수 있다. unmatched 열은 후자에서 지지를 못 받은 수이며, public과 new의 unmatched 행은 원래 주석에 배정되지 않은 후보를 뜻한다. |

본편에서 present는 해당 시점의 YOLO 비교 출력이며 independent는 PDG01의 T에 해당한다. independent는 시간 격자 밖에서 비어 있다. before와 after는 각각 직전·직후 4개 관측에서 같은 출력으로 연속 두 번의 지지가 있을 때다. distant는 60~61.5초 차이 대조다. common은 둘 다 계산 가능할 때의 분모다. 여러 모델이 각각 다른 근거를 낼 수 있어 single과 dual을 합하지 않는다. aux는 SE나 X, self는 H다. 같은 모델의 다른 배율 및 한 장면의 반복 관측은 독립된 차량 정답이 아니다. 비어 있는 비적용 항목은 실패 수로 해석하지 않는다.

S의 표시 조건은 중복을 허용한다. 소형은 원래 예측 마스크를 긴 변 960으로 환산한 면적 기준이다. 공개 소형 정답은 원본 주석 픽셀 기준이다. 공개 평가에서 새 주석과 미대응은 S 전체를 일대일로 배정한 결과를 고정해 구분했다. 후보를 지운 다음 재배정해서 얻은 성능을 뜻하지 않는다.
