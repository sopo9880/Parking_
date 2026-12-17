"""Shared small presentation adapter. Only counts and analytic toy inputs are embedded."""
import json
from config_dw import LM


def bar(label,a,b,mood='dark'):
    return dict(label=label,value=a/b if b else 0,display=f'{100*a/b:.1f}%' if b else '미정',
                note=f'{a:,}/{b:,}',mood=mood)


def card(label,title,headline,body,stat,rows=None,axis='유효 정합률',note='적중 / 양성',track=None):
    return dict(label=label,title=title,headline=headline,body=body,stat=stat,
                rows=rows,axis=axis,note=note,track=track)


def page(here,ident,title,section,sketch,study,foot,palette):
    s=(LM/'metric.template').read_text('utf8')
    a,b=s.index('function move(t)'),s.index('function show(i,j)')
    s=s[:a]+(here/'animation.js').read_text('utf8')+s[b:]
    a=s.index(" el('foot').textContent=")
    b=s.index(" for(const k of ['ticks'",a)
    s=s[:a]+" el('foot').textContent=i===0?"+json.dumps(foot,ensure_ascii=False)+":'공개 주차장의 수치 주석을 투영한 모의 관측입니다. 실제 세 CCTV의 검출 성능이 아닙니다.';\n"+s[b:]
    for bef,aft in [('LM01',ident),('같은 거리, 다른 눈금',title),('위치와 거리',section),
                    ('합성 거리 실험','가상 입력 실험'),('같은 거리만큼 이동한 두 가상 차와 위치별 거리 눈금',sketch),
                    *zip(('#14223e','#1b5eae','#e2ecfa','#244e91','#1e3050'),palette)]:
        s=s.replace(bef,aft)
    return s.replace('@@DATA@@',json.dumps(study(),ensure_ascii=False,allow_nan=False,
                                           separators=(',',':')).replace('</','<\\/'))
