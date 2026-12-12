"""Render an aggregate-only interactive report from an explicit allowlist."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import os,json,subprocess,shutil
src=Path(os.environ['LOCALAPPDATA'])/'ParkingBananaValidation'
dest=Path(__file__).resolve().parents[1]/'reports'/'banana-validation'
dest.mkdir(parents=True,exist_ok=True)
for f in ['field.json','field.csv','synthetic.json','indoor.json','match.json','sensitivity.json','background.json','browser.json']:
    shutil.copyfile(src/f,dest/f)
summary=json.loads((dest/'field.json').read_text())
html="""<!doctype html><html lang="ko"><meta charset="utf-8"><title>주차장 지면 검증</title>
<style>body{background:#101923;color:#f5f8ff;font:20px system-ui;margin:5vh 6vw}h1{font-size:40px;margin:10px 0}small,p{color:#afc3d9}button{font:inherit;background:#243445;color:white;border:0;border-radius:10px;padding:12px 25px;margin-right:10px}button.active{background:#86ebcf;color:#11222d}section{display:grid;grid-template-columns:180px 1fr 110px 180px;align-items:center;gap:18px;padding:14px 0;border-bottom:1px solid #284055}div{background:#233343;height:14px;border-radius:8px}i{display:block;height:100%;border-radius:8px}strong{color:#ffbf80}nav{margin:28px 0}</style>
<small>REALITY VIEW　 /　 GEOMETRY CHECK　　 1603f74</small>
<h1>지면의 시간 일관성과 구조 검증</h1>
<p>두 구간의 투영 차이 p95 · 청록색은 0.300H 이하　 /　오른쪽은 보정에 쓰지 않은 구조 후보의 잔차</p>
<nav></nav><main></main>
<p><strong>물리 좌표 채택 보류</strong>　선분의 실제 평행·수직 여부와 시설 내 거리 척도는 미검증입니다.</p>
<script>
const data=DATA, labels=['연구 80','상대 깊이','깊이 이동','스케일 + 이동','역깊이 이동','Normal 단독','강건 결합','기존 F'];
function show(i){
 document.querySelectorAll('button').forEach((b,j)=>b.className=i===j?'active':'');
 const d=Object.values(data)[i].methods;
 document.querySelector('main').innerHTML='<section><small>방법</small><small>시간 구간 간 차이</small><small>p95 H</small><small>'+(i===2?'수직선 잔차 px':'바닥선 방향 편차 °')+'</small></section>'+Object.values(d).map((m,j)=>{
 let x=m.p95_H,e=m.vertical_px??m.floor_dispersion_deg;
 return '<section>'+labels[j]+'<div><i style="width:'+x*85+'%;background:'+(x<=.3?'#75ddc5':'#91a9cf')+'"></i></div><b>'+x.toFixed(3)+'</b><b>'+e.toFixed(3)+'</b></section>'
 }).join('');
}
['좌상','좌하','우하'].forEach((name,i)=>{const b=document.createElement('button');b.textContent=name;b.onclick=()=>show(i);document.querySelector('nav').appendChild(b)});show(0);
</script></html>"""
p=dest/'compare.html'
p.write_text(html.replace('DATA',json.dumps(summary)),encoding='utf8')
with sync_playwright() as api:
    b=api.chromium.launch(channel='msedge',headless=True)
    page=b.new_page(viewport={'width':1440,'height':960})
    page.goto(p.as_uri())
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','image2pipe','-framerate','3','-i','-','-pix_fmt','yuv420p','-vcodec','libx264','-movflags','+faststart',str(dest/'comparison.mp4')],stdin=subprocess.PIPE)
    for i in range(3):
        page.locator('button').nth(i).click()
        assert page.locator('section').count()==9
        if i==2:page.screenshot(path=dest/'comparison.png')
        proc.stdin.write(page.screenshot()*12)
    proc.stdin.close()
    assert proc.wait()==0
    b.close()
