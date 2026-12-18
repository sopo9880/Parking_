# 설계 및 검산
사전 등록 7c3cc90. SegNet-Tutorial 고정 리비전 bb68b64e72cb004b3ed927fee0f5624dd8097498에서 233개의 사진 및 233개의 정답 파일을 각 Git blob 값과 비교했다. 모델 스냅샷 de01bae28967510f9ddd496c60a969357195400c, 512 입력, 모델 재학습 없음. RGB 사진만으로 233장 출력을 저장한 뒤 SHA cd269e21c451865a7068713105bdcdbf97afef977acc4e82d801b65de967853d로 봉인. 공식 주석의 미표기 11은 유효 픽셀에서 제외.
주 절차는 OpenCV 연결성분, 독립 검산은 SciPy 이진 전파를 사용했다. 40,262,400개 원본 화소, 932개의 방법별 마스크, 추가 후보 58,462화소 분류가 일치했다. 두 시퀀스에서 처음·중간·마지막 6장 GPU 전체 클래스 지도도 동일. 모델 호출은 본시험 233장 및 재검산 6장. 집계와 합성 그림만 게시한다.
재현: 고정 공개 리비전의 CamVid/test, testannot와 주석 매핑 Scripts/test_segmentation_camvid.py; 로컬 모델 RGC01_MODEL, 공개 자료 RGC01_DATA 경로 지정. freeze_rgc.py → score_rgc.py → audit_rgc.py. 공개 패키지는 verify.py로 자료 없이 단위시험·결과 해시·200프레임 시연을 확인할 수 있다.
