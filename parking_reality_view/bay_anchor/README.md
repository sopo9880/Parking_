# APX01 재현
[결과](../reports/bay-anchor/README.md) · [규약](PROTOCOL_ko.md) · [공개 데이터·차량과 점유면의 연계 정의](https://github.com/DSBD-Research/MetaPKLot-Dataset) · [H 검출기와 평가 자료](../reports/vehicle-masks/validation.md).
1. 기존 VM01의 공개 H 예측, 추가 PUCPR/UFPR04 브리지와 MetaPKLot original/cars, original/spots 아카이브를 허가된 로컬 환경에 준비한다. 이 연구 폴더에서 `python -B fit_predict.py`. 학습용 UFPR05의 주석만 열고, 분리된 평가 카메라에서는 H 상자/마스크만으로 점을 낸다. 계수·개별 점들은 APX01_STORE에만 남긴다.
2. 봉인 후 `python -B score.py` 실행. NumPy/SciPy/OpenCV 사용. 공식 점유 car_id를 이용해 사람 참값을 구성한 뒤에야 평가 불가능·검출 누락·점 위치 오류를 구분한다. 모델이 그 ID나 주차면을 입력받은 것이 아니다.
3. 공개 파일만 검사: `python -B parking_reality_view/bay_anchor/verify.py`(Python/NumPy/ffmpeg/ffprobe). 모든 위치를 재생성하지 않고 제출한 집계와 다섯 기준, 해시, 합성 시연 디코딩을 점검한다. 검사 가능한 자료와 미제공 자료는 명확히 구분한다.

