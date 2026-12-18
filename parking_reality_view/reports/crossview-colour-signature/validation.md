# 1차 자료, 설계, 독립 검산
Lin, Lockyer 및 Starwit Technologies GmbH (2025), [RoundaboutHD, University of Bath Research Data Archive](https://doi.org/10.15125/BATH-01574). [배포처](https://researchdata.bath.ac.uk/1574/)의 네 비중첩 CCTV, 4K/15fps 기준 자료를 사용했다. ZIP 전체 8GB를 받지 않고 기존에 확인한 중앙 색인과 HTTP Range에서 공식 query 크롭에 해당하는 약 39MB만 메모리로 읽었다. 입력 1,171개 ZIP 로컬 헤더·파일명·CRC·압축 해제 크기와 해시를 확인했다. 인물·차량 영상, 번호, 개별 색상·묘사·평가용 식별자나 학습 가중치는 공개하지 않는다.
 
같은 주석 차량/카메라 안에서 중간 시각 크롭을 사용하는 폐쇄형 벤치 구성이다. 타깃 카메라에 같은 차량이 없는 질의도 포함한다. 4개 평가 카메라에 각각 119/150/170/132장이 있었다. 각 타깃 카메라는 차량당 하나뿐이므로 해당 차량이 있을 때 상위 5개 무작위 적중 기대 확률은 정확히 5/후보 수다. 시야 조합과 같은 차량의 재등장을 독립 표본처럼 합산하지 않는다. 지역별 한 장소의 교차로이지 독립된 주차장들이 아니다.
 
선택기에는 평가 차량의 원 ID·파일명·시각을 전달하지 않는다. 후보 동점은 JPEG 바이트 해시순이다. 정답 차를 포함하는지, 가능한 후보 전부가 같은지, 정답의 배열 순위와 처음 일치한 순위를 독립 확인했다. 분모와 출력 순위 히스토그램으로 12×4방법의 top1/5/10과 무작위 기대값을 다시 계산했다. 밝기 보정치는 개발 차량만으로 계산했다. 장소·카메라 노출 차이 및 주변 배경에 따른 색 왜곡을 직접 분리한 실험이 아니다.
 
공식 중앙 색인 캐시가 있는 연구 컴퓨터: `python -B parking_reality_view/crossview_colour_signature/run.py prepare`, 이어서 `freeze`, `score`. 공개 코드 독립 검산: `python -B parking_reality_view/crossview_colour_signature/verify.py` (NumPy, Pillow, ffprobe). 합성 클립은 960×540, 200프레임·20fps이며 원사진을 넣지 않았다.
