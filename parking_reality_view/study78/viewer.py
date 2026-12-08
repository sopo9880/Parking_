"""Write an offline evidence viewer. Geometry appears only when a floor OBJ exists."""
import json

from collect import VIEWS, WINDOWS


def mesh_points(path):
    if not path.is_file():
        return []
    vertices = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            x, _, z = map(float, line.split()[1:])
            vertices.append((x, z))
    return [vertices[i:i + 4] for i in range(0, len(vertices), 4)]


def generate(out, summary):
    data = {}
    for tile in VIEWS:
        data[tile] = {"status": summary[tile]["affine_floor_mesh"], "windows": {}}
        for phase, windows in WINDOWS.items():
            for name, start, stop in windows:
                path = out / phase / name / tile
                data[tile]["windows"][name] = {"label": f"{name} · {start}–{stop} s",
                                               "files": path.relative_to(out).as_posix(),
                                               "faces": mesh_points(path / "floor.obj")}
    source = r"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Parking Reality View · 연구 78</title>
<style>
:root{color-scheme:dark;font:16px/1.5 system-ui;background:#101316;color:#e8eeef}
*{box-sizing:border-box}
body{max-width:1400px;margin:auto;padding:clamp(16px,4vw,56px)}
h1{font-size:clamp(1.85rem,4vw,3rem);margin:0 0 .2em;letter-spacing:-.035em}
p{color:#aebbc2;margin:.2em 0 1.3em}
.controls{display:flex;gap:14px;flex-wrap:wrap;margin:24px 0}
label{display:grid;gap:6px;color:#bcd0da;font-size:.84rem;min-width:min(185px,100%)}
select{font:inherit;background:#202931;color:#fff;border:1px solid #415763;border-radius:7px;padding:9px}
.status{color:#f7d68d;border-left:3px solid #d8ae5e;padding:10px 14px;background:#22231f;margin-bottom:20px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr));gap:16px}
figure{margin:0;background:#1a2227;border:1px solid #33424b;border-radius:12px;overflow:hidden}
figcaption{padding:10px 14px;color:#d7e3e9}
img,canvas{width:100%;height:auto;display:block}
canvas{touch-action:none;background:#192128;cursor:grab;aspect-ratio:16/9}
a{color:#aadee7}
</style>
<header>
<h1>Parking Reality View</h1>
<p>연구 78 · 고정 CCTV 3대의 독립 복원 실험</p>
</header>
<div class="controls">
<label>카메라<select id="camera"><option value="top_left">CCTV 1 · 좌상</option>
<option value="bottom_left">CCTV 2 · 좌하</option><option value="bottom_right">CCTV 3 · 우하</option></select></label>
<label>영상 구간<select id="window"></select></label>
<label>비교 자료<select id="layer"><option value="floor-mask.png">바닥 증거 (C)</option>
<option value="floor-fused-mask.png">깊이 결합 바닥 후보 (D)</option>
<option value="static-background.png">차량을 가린 정적 배경</option>
<option value="structure-labels.png">바닥 · 벽 · 기둥 · 천장</option>
<option value="foreground-glare.png">차량 움직임 후보 · 반사 의심</option>
<option value="depth-v2.png">V2 상대 깊이</option><option value="depth-da3.png">DA3 상대 깊이</option>
<option value="line-proposals.png">바닥의 밝은 선 후보</option><option value="top-view.png">탑뷰 (공간 검증 통과 시)</option>
<option value="comparison.png">전체 비교</option></select></label>
</div>
<div id="status" class="status" role="status"></div>
<main>
<figure><figcaption>보정된 CCTV 표본</figcaption><img id="raw" alt="보정된 CCTV 표본"></figure>
<figure><figcaption id="legend">복원 증거</figcaption><img id="layerImage" alt="선택한 복원 증거">
<p id="swatches" style="padding:9px 14px 0"></p><p style="padding:0 14px"><a id="metrics">구간 지표 JSON</a> · <a id="aggregate">전체 표본의 누적 바닥 증거</a></p></figure>
<figure id="model" hidden><figcaption>추정 바닥 패치 · 드래그로 회전 · 휠로 확대</figcaption>
<canvas id="canvas" width="800" height="450" aria-label="상대 좌표의 관측 바닥 패치"></canvas></figure>
</main>
<script id="source" type="application/json">PAYLOAD</script>
<script>
const data=JSON.parse(document.querySelector('#source').textContent);
const byId=id=>document.getElementById(id);
const camera=byId('camera'), windowChoice=byId('window'), layer=byId('layer');
const canvas=byId('canvas'), ctx=canvas.getContext('2d');
let yaw=-.3, pitch=.72, zoom=1.2, faces=[], drag=null;
function draw(){
  ctx.clearRect(0,0,800,450);
  const point=([x,z])=>[(x*Math.cos(yaw)-z*Math.sin(yaw))*530*zoom+400,
    (x*Math.sin(yaw)+z*Math.cos(yaw))*Math.sin(pitch)*530*zoom+225];
  ctx.fillStyle='#63a7aa';
  for(const face of faces){
    ctx.beginPath();
    face.map(point).forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
    ctx.closePath();ctx.fill();
  }
}
function show(){
  const set=data[camera.value], row=set.windows[windowChoice.value];
  byId('raw').src=row.files+'/original.png';
  byId('layerImage').src=row.files+'/'+layer.value;
  byId('metrics').href=row.files+'/metrics.json';
  byId('aggregate').href='cumulative/'+camera.value+'/comparison.png';
  const descriptions={
    'structure-labels.png':'초록 바닥 · 청록 벽 · 분홍 기둥 · 파랑 천장 · 짙은 회색 UNKNOWN',
    'foreground-glare.png':'파랑 정차 후보 · 주황 이동 후보 · 자주 움직임 미확정 · 청록 반사 의심',
    'depth-v2.png':'밝을수록 가까운 상대 깊이 · 짙은 회색은 관측 부족',
    'depth-da3.png':'밝을수록 가까운 상대 깊이 · 짙은 회색은 관측 부족',
    'floor-fused-mask.png':'흰색은 분할과 두 깊이 모델이 함께 지지한 바닥 후보',
    'floor-mask.png':'흰색은 여러 시각에서 반복 분류된 바닥 후보',
    'line-proposals.png':'노란 선은 밝은 바닥 선분 후보',
    'static-background.png':'짙은 회색은 반복 관측이 부족한 픽셀'
  };
  byId('swatches').textContent=descriptions[layer.value]||'';
  byId('legend').textContent=layer.selectedOptions[0].textContent;
  faces=row.faces;
  byId('model').hidden=!faces.length;
  byId('status').textContent=faces.length?'상대 좌표의 추정 바닥 패치 · 빈 영역은 UNKNOWN':
    '탑뷰 및 3D UNKNOWN · 바닥 후보와 깊이 등 중간 증거를 볼 수 있습니다.';
  if(faces.length) draw();
}
function list(){
  const rows=data[camera.value].windows;
  windowChoice.replaceChildren(...Object.entries(rows).map(([id,row])=>new Option(row.label,id)));
  windowChoice.value='val2'; show();
}
camera.addEventListener('change',list);
windowChoice.addEventListener('change',show);
layer.addEventListener('change',show);
canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.014;
  pitch=Math.min(1.55,Math.max(.08,pitch+(e.clientY-drag[1])*.014));drag=[e.clientX,e.clientY];draw();});
for(const ev of ['pointerup','pointercancel']) canvas.addEventListener(ev,()=>{drag=null;});
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.min(4,Math.max(.3,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
list();
</script></html>
"""
    # Escape angle brackets without HTML entities inside the raw JSON script element.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (out / "viewer.html").write_text(source.replace("PAYLOAD", payload), encoding="utf-8")
