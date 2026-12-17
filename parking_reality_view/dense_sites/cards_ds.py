"""Narrative views generated only from DS01's aggregate reports."""
from collections import Counter
import json
from tables_ds import SRC,load,pct,delta,num,share,metrics,name

def card(title,tab,note,number,label,rows,graphic,caption,signal=""):
    return dict(title=title,tab=tab,note=note,number=number,label=label,
                rows=rows,graphic=graphic,caption=caption,signal=signal)


def bars(rows):
    return dict(type="bars",rows=rows)


def build():
    c=load("counts")["data"]
    r=load("results")
    x=load("cross-counts")["data"]
    j=load("crossover")
    w=load("companion")
    u=load("runs")["data"]
    v=c["V"]["D"]["total"]
    pages=[]
    def scene(label,tag,options):
        pages.append(dict(label=label,tag=tag,options=options))
    scene("두 번의 누락","판독 원리  /  합성 도식",[
        card("두 사진에서 모두 놓친 차를 찾을 수 있을까?", "기본 관측 I",
             "가운데 노란 차에는 기본 검출 상자가 없다. 한쪽의 상자를 반대편으로 옮기는 방식으로는 비교를 시작할 수 없다.",
             num(v["neither"]),"두 사진 모두 놓친 기회",
             [["평가 시야","CNR 홀수 5대"],["사진 쌍",num(v["pairs"])+"쌍"],["같은 주석 ID",num(v["same"])+"건"]],
             dict(type="drawing",mode=0),"도식은 가상 예시다. 집계는 실제 공개 사진으로 계산했다."),
        card("기존 상자와 무관하게 사진을 다시 읽는다", "새 위치 후보",
             "별도 검출기 D가 매 사진에서 직접 위치를 찾는다. I와 중복되지 않는 후보만 남기고, 원래 관측은 지우지 않는다.",
             num(v["added_ok"]),"추가로 맞힌 사진별 위치",
             [["추가 후보",num(v["added"])+"건"],["남은 정답",num(v["gt"]-v["correct"])+"건"],["위치 정밀도",pct(v["added_ok"]/v["added"])]],
             dict(type="drawing",mode=1),"새 위치를 확인한 횟수다. 같은 차량이 여러 장에 등장할 수 있다."),
        card("위치를 두 번 찾고, 같은 차로 연결해야 한다", "연결 추정",
             "두 위치가 모두 맞고 두 주석 ID가 같아야 적중이다. 실행 중에는 정답 ID를 볼 수 없으므로 연결을 추정으로만 남긴다.",
             num(v["hit"]),"올바르게 복구한 연결",
             [["연결 제안",num(v["pred"])+"건"],["미적중",num(v["pred"]-v["hit"])+"건"],["전체 복구율",pct(v["hit"]/v["neither"])]],
             dict(type="drawing",mode=2),"같은 자리에 다른 차가 들어와도 위치는 이어질 수 있다. 실제 신원을 확정하지 않는다.")])
    options=[]
    for key,tab,title,note in [
        ("V","미학습 시야 V","새 시야에서는 기존 대조군 H가 앞섰다",
         "D가 R보다 향상됐지만 복구 정밀도 80%와 재현율 20%에 못 미쳤다. 주요 판정 A는 미달이다."),
        ("S","학습 시야 S","다른 날짜의 같은 시야에서는 순서가 바뀌었다",
         "이 사진들은 훈련에 쓰지 않았다. 다만 D는 같은 카메라의 다른 날짜를 보고 배웠다. 새 시야와 같은 조건이 아니다."),
        ("U","별도 자료 U","별도 카메라에서는 검출 기회부터 적었다",
         "UFPR05에서 I가 양쪽을 모두 놓친 기회는 14건이었다. 이틀뿐인 결과로 우열이나 전이 성능을 판단하지 않는다.")]:
        tabset=r["metrics"][key]
        a=tabset["D"]["link"]
        lines=[]
        for method,text,col in [("D","혼합 학습 D","cyan"),("H","다른 검출기 H","cream"),("R","PK만 학습 R","orange")]:
            q=tabset[method]["link"]
            lines.append([text,q["f1"],f'{q["hit"]:,} 적중 / {q["predicted"]:,} 제안',col])
        options.append(card(title,tab,note,pct(a["f1"]),"D의 추가 연결 F1",
                 [["양쪽 미적중 기회",num(a["possible"])+"건"],["정밀도",pct(a["precision"])],["재현율",pct(a["recall"])]],
                 bars(lines),"표시는 F1이다. 정밀도는 제안 중 적중, 재현율은 전체 기회 중 적중 비율이다."))
    scene("첫 판정","사전 시험  /  두 위치의 동시 복구",options)
    options=[]
    for subset,tab,title,msg in [("","원본 크기","같은 사진을 두 모델로 읽어 시야 차이를 비교했다",
              "기본 크기에서는 9대 중 8대가 학습 시야에서 더 좋았다. 학습 카메라와 함께 배경·차량 분포도 달라진다."),
             ("75","1.75배 확대","단순 확대는 모든 시야에서 성능을 떨어뜨렸다",
              "학습 시야와 미학습 시야 모두 원본 크기보다 F1이 낮았다. 두 경우 모두 카메라 9대에서 같은 방향이었다.")]:
        a,b="seen"+subset,"held"+subset
        info=j["effects"][a+"-"+b]
        rows=[]
        for k,tag,col in [("seen","학습 시야","cyan"),("held","미학습 시야","orange")]:
            for suf in ("","75"):
                pred=j["metrics"][k+suf]["link"]
                rows.append([tag+(" · 확대" if suf else " · 원본"),pred["f1"],f'{pred["hit"]}건 적중',col if suf==subset else "dim"])
        options.append(card(title,tab,msg,delta(info["diff"]),"학습 시야 − 미학습 시야 F1",
                        [["같은 기회","1,951건"],["날짜 구간 하한",delta(info["ci"]["low"])],["날짜 구간 상한",delta(info["ci"]["high"])]],
                        bars(rows),"같은 날짜의 모든 카메라를 묶어 20,000번 다시 뽑은 95% 구간이다."))
    scene("시야 교차","사후 대조  /  같은 사진 1,729장",options)
    charts=[]
    keys=sorted(x["seen"]["cameras"])
    for k,tag,title in [("seen-held","학습 효과","시야 차이는 카메라에 따라 달랐다"),
                        ("seen75-seen","확대 효과","이미 학습한 시야도 확대하면 더 놓쳤다")]:
        q=j["effects"][k]
        chart=[[name(cam),q["by_camera"][cam]] for cam in keys]
        charts.append(card(title,tag,"전체 평균에 가려지는 예외를 확인한다. 한 대씩 뺀 결과가 같더라도 새 시설의 성능을 보장하지는 않는다.",
              str(q["positive"])+" / 9","F1이 오른 카메라",
              [["시야 단순평균",delta(q["mean_camera"])],["가장 큰 차이",delta(max(v for _,v in chart))],["가장 작은 차이",delta(min(v for _,v in chart))]],
              dict(type="delta",rows=chart),"F1 차이 · "+("학습 시야에서 미학습 시야를 뺀 값이다." if k=="seen-held" else "학습 시야 확대에서 원본 크기를 뺀 값이다.")))
    scene("카메라별","사후 대조  /  같은 장면의 F1 차이",charts)
    options=[]
    for k,tag,note in [("V","새 시야 V","후보 자체가 없는 경우와 점수가 기준에 닿지 못한 경우가 다르다. 낮은 점수가 모두 진짜 차량이라는 뜻은 아니다."),
                       ("S","익숙한 시야 S","학습 시야에서도 후보가 기존 관측과 겹치면 중복을 피하기 위해 추가하지 않는다. 이 과정에서 정답도 빠질 수 있다.")]:
        fields=u[k]["D"]["stages"]
        total=sum(fields.values())
        lines=[[lab, fields[t]/total,f"{num(fields[t])}건",col] for lab,t,col in
               [("위치 적중","hit","cyan"),("낮은 점수","score","orange"),("저장 후보 미적중","unseen","cream"),("중복 제외","filter","dim")]]
        options.append(card("남은 누락은 어느 단계에서 생겼나?",tag,note,num(total),"두 사진에서 확인한 끝점",
                   [["위치 적중",num(fields["hit"])+"건"],["점수 기준","0.50"],["배정 경합",str(fields["competition"])+"건"]],
                   bars(lines),"두 사진에서 같은 차를 놓친 경우마다 끝점은 둘이다. 제안 점수는 확률이 아니다."))
    scene("실패 지점","사후 분석  /  독립 검출기 D",options)
    options=[]
    for k,title,tag,note in [("V","오래 이어진 제안도 틀릴 수 있다","새 시야 V","미적중 연결 67건 중 35건은 4회 이상 이어진 오판에 속했다. 오래 보였다는 이유만으로 차가 있다고 확정할 수 없다."),
                              ("S","맞힌 연결도 같은 차를 반복해 센다","익숙한 시야 S","188건을 복구해도 이 숫자가 차량 188대는 아니다. 카메라·날짜·주석 ID로 묶으면 적중이 있던 그룹은 59개다.")]:
        z=u[k]["D"]
        bad=z["links"]["invalid"]
        good=z["links"]["valid"]
        options.append(card(title,tag,note,str(bad["longest"])+"회","최장 미적중 연속 구간",
             [["전체 미적중",str(bad["links"])+"건"],["미적중 연속열",str(bad["runs"])+"개"],["복구한 그룹",f'{z["groups_with_hit"]} / {z["groups"]}']],
             dict(type="runs",bad=bad["longest"],good=good["longest"]),"같은 사진 속 같은 추가 후보로 이어진 연결만 한 연속열로 센다. 칸 하나는 연결 한 건이다."))
    scene("연속 오류","사후 분석  /  지속은 확신이 아니다",options)
    options=[]
    for a,b,tab,note in [("M","D","새 시야 D + H","H가 놓친 한 건을 더 맞혔지만 34건을 더 제안했다. 제안 수가 함께 늘어 종합 점수가 오히려 떨어졌다."),
                         ("N","O","익숙한 시야 O + H","세 건을 더 맞혀 H보다 2.62%p 높았지만 목표 3%p에 못 미쳤다. 세 날 중 하루에서만 개선됐다.")]:
        e=w["decisions"][a]
        q=metrics(w["data"][a]["total"])["link"]
        rows=[]
        for label,key,style in [(b+" + H",a,"cyan"),("대조군 H","H","cream"),("독립 검출기 "+b,b,"orange")]:
            entry=metrics(w["data"][key]["total"])["link"]
            rows.append([label,entry["f1"],f'{entry["hit"]} 적중 / {entry["predicted"]} 제안',style])
        options.append(card("두 검출기의 장점을 그대로 합칠 수 있을까?",tab,note,delta(e["gains"]["H"]["f1"]),"H 단독 대비 결합 F1 차이",
              [["양쪽 미적중 기회",str(q["possible"])+"건"],["결합 정밀도",pct(q["precision"])],["경보 비용 충족",f'{e["safe"]} / 10']],
              bars(rows),"별도 W 279장 · 264쌍 · 같은 시설 3일. 학습·주 평가와는 다른 사진이지만 이전 진단에 포함됐다."))
    scene("결합 시험","추가 실험  /  DS01에서 따로 남긴 사진",options)
    agg=Counter()
    daily=Counter()
    for k in ("S","V","U"):
        agg.update(c[k]["D"]["total"])
        daily.update(u[k]["D"]["days"])
    def summed(t):
        return agg["in_"+t]+agg["out_"+t]
    old,new=summed("b_tp"),summed("d_tp")
    fp0,fp1=summed("b_pred")-old,summed("d_pred")-new
    scene("경보 비용","가상 변경  /  적용하지 않은 결과",[
        card("합계가 좋아져도 놓치는 변화가 있다","전체",
             "D 후보를 더했을 때 가상의 등장·소실 정답은 149건 늘고 12건 사라졌다. 기존 적중의 상실을 순증가로 가리지 않았다.",
             num(summed("lost"))+"건","이전에는 맞혔던 변화의 상실",
             [["주석 변화",num(summed("gt"))+"건"],["추가 적중","+"+str(summed("gained"))+"건"],["오경보 감소",num(fp0-fp1)+"건"]],
             dict(type="flow",old=old,new=new,prior=fp0,final=fp1),
             "V·S·U를 합친 집계다. 실제 차단기 통과나 시설 출입이 아닌 사진 주석의 변화를 비교했다."),
        card("카메라 합산과 날짜별 위험은 다르다","날짜 분리",
             "주석 변화가 20건 이상인 구간만 살폈다. 집계 기간을 하루씩 나누면 오경보가 늘거나 기존 적중 상실이 기준을 넘는 경우가 있었다.",
             f'{daily["medium_fail"]} / {daily["medium_total"]}',"날짜별 비용 기준 초과",
             [["카메라 × 방향","20개"],["날짜로 세분","180개"],["20건 미만 제외",str(daily["small"])+"개"]],
             dict(type="risk",n=daily["medium_total"],miss=daily["medium_fail"]),
             "주 판정 B는 카메라·방향별 합산 20/20 충족이다. 날짜 분석은 이후에 따로 시행했다.")])
    scene("결론","결정  /  검토용 연구 자산",[
        card("위치 후보를 남기되 자동 삭제는 하지 않는다","다음 판단",
             "후보와 기존 관측을 구분하고 새 연결은 검토용으로만 둔다. 독립 현장 정답과 다른 시설의 전이 검증 없이는 세 화면의 고유 대수를 확정하지 않는다.",
             "검토 전용","운영 앱 · 기존 모델 유지",
             [["새 위치 판정 A","미달"],["경보 비용 B","합산 충족"],["별도 결합 시험","미달"]],
             dict(type="end"),"모든 도식은 합성이고 수치는 공개 자료를 로컬에서 측정한 집계다. Jetson 실시간 성능은 검증하지 않았다.")])
    return pages


def html():
    text=(SRC/"exhibit.template").read_text(encoding="utf8")
    return text.replace("@@PAGES@@",json.dumps(build(),ensure_ascii=False,allow_nan=False,
                   separators=(",",":"))).encode("utf8")
