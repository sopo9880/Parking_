# 재현과 범위
출발 29f0171, 사전등록 253ffcd. [MetaPKLot 공개 출처](https://github.com/DSBD-Research/MetaPKLot-Dataset). 두 시설 32쌍씩, PUCPR 21일·UFPR04 11일. 원래 EPR01 512장, 이전 NVP01/PCD01 쌍, ICR01 신규 64장과 사진 ID가 겹치지 않게 선별했다. 새 사진은 같은 현장·비슷한 시기의 원본이지 새 카메라가 아니다. 무작위 합성 조명은 실험 입력으로 쓰지 않았다. 모델은 앞선 시설 전이 연구와 같은 UFPR05 판독기를 그대로 사용했다.

페어 고정 SHA 4f543e493d8f2b79861e53bbcdf97e454c1c29bf8bec73af6d4d057713447c77, 예측 봉인 c6b15ace7686a2e9822d1fae42b36adad61f15958b1b26f816264a6f921fe176. 독립 정렬·중앙값 및 전체화면 폴리곤 재등록으로 24,768개 방향 판정과 4,763개 등록 위치쌍 대조. 시설별 한 쌍씩 원본 4장을 다시 읽고 테두리 중앙값을 별도 방식으로 구성해 모두 같은 보정계수와 1,548개 점수를 얻었다(최대 차 0). 독립 시험 8개·파일 SHA·합성 200프레임은 python -B parking_reality_view/local_exposure/verify.py. 원본 사진, 위치, 차량 주석 및 모델 가중치를 배포하지 않았다.
