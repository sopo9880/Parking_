"use strict";
const el=id=>document.getElementById(id);
const cameras=["top_left","bottom_left","bottom_right"];
const names={top_left:"좌상 CCTV",bottom_left:"좌하 CCTV",bottom_right:"우하 CCTV",original:"원본 모니터 영상"};
const types={identity:"동일 차량",tracking:"추적 연결",detection:"차량 검출",origin:"차량 출신",
  observation:"관측 지속",action:"차량 행동",facility:"시설 진입·이탈",direction:"이동 방향",
  parking:"주차면 후보",occupancy:"주차면 점유",global_loss:"세 화면 전체 관측 단절",reappearance:"후속 재등장",parking_action:"주차 위치 변화"};
const previousReviewMs=Number(localStorage.getItem("parkingReviewElapsedMs"))||0;
const ui={data:null,case:null,statuses:{},order:[],players:[],original:false,zoom:null,
  boxes:{},loadToken:0,draftTimer:null,pendingSave:Promise.resolve(),session:Date.now(),
  opened:Date.now(),doneInSession:0,reviewSeconds:0,dirty:false,raw:null,rawToken:0,viewed:new Set(),continuous:false,loading:false,seen:new Set()};

async function api(path,body){
  const opts=body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{};
  const r=await fetch(path,opts);
  const value=await r.json();
  if(!r.ok)throw Error(value.error||"요청을 처리할 수 없습니다.");
  return value;
}
function format(s){
  const seconds=Math.max(0,Number.isFinite(s)?s:0);
  return String(Math.floor(seconds/60)).padStart(2,"0")+":"+String((seconds%60).toFixed(2)).padStart(5,"0");
}
function duration(s){
  if(!Number.isFinite(s))return "산정 대기";
  return s>=3600?Math.floor(s/3600)+"시간 "+Math.round(s%3600/60)+"분":Math.floor(s/60)+"분 "+Math.floor(s%60)+"초";
}
function make(tag,text){
  const x=document.createElement(tag);
  if(text!==undefined)x.textContent=text;
  return x;
}
function showError(s){ el("save").textContent=s; }
function master(){return ui.players.find(p=>!p.video.error)?.video||ui.players[0]?.video;}
function getTime(){return (master()?.currentTime||0)+(ui.players[0]?.camera==="original"?(ui.raw?.start||0):0);}
function pause(){ui.players.forEach(p=>p.video.pause());el("play").textContent="재생";}
function seek(t){
  const when=Math.max(0,Math.min(1230,Number(t)));
  if(ui.original&&ui.data.segmented_original&&(!ui.raw||when<ui.raw.start||when>ui.raw.end)){
    prepareRaw(when);
    return;
  }
  const local=Math.max(0,when-(ui.original?ui.raw?.start||0:0));
  ui.players.forEach(({video})=>{
    if(video.readyState)video.currentTime=Math.min(local,Number.isFinite(video.duration)?video.duration:local);
    else video.addEventListener("loadedmetadata",()=>{video.currentTime=Math.min(local,video.duration);},{once:true});
  });
  el("scrub").value=when;
  el("clock").value=format(when);
}
async function toggle(){
  const v=master();
  if(!v)return;
  if(!v.paused){pause();return;}
  const t=v.currentTime;
  try{
    await Promise.all(ui.players.map(async p=>{
      if(Math.abs(p.video.currentTime-t)>.12)p.video.currentTime=t;
      await p.video.play();
    }));
    el("play").textContent="일시 정지";
  }catch(err){pause();el("mediaMessage").textContent="영상 재생을 시작하지 못했습니다. 설치된 Edge 또는 Chrome에서 코덱을 확인하세요.";}
}
async function prepareRaw(t){
  const token=++ui.rawToken;
  pause();
  el("mediaMessage").textContent="선택한 원본 구간을 로컬에서 준비하고 있습니다.";
  for(let tries=0;tries<120;tries++){
    if(token!==ui.rawToken||!ui.original)return;
    try{
      const value=await api("/api/raw-segment?time="+encodeURIComponent(t));
      if(token!==ui.rawToken||!ui.original)return;
      if(value.status==="ready"){ui.raw=value;if(value.sha256)ui.viewed.add(value.start);players(t);return;}
      if(value.status==="error"){el("mediaMessage").textContent=value.message;return;}
    }catch(err){el("mediaMessage").textContent=err.message;return;}
    await new Promise(resolve=>setTimeout(resolve,1200));
  }
  if(token===ui.rawToken)el("mediaMessage").textContent="원본 응답이 지연됩니다. 보정 화면을 사용하거나 다시 시도할 수 있습니다.";
}
function players(at){
  if(ui.original&&ui.data.segmented_original&&(!ui.raw||at<ui.raw.start||at>ui.raw.end)){
    prepareRaw(at);
    return;
  }
  pause();
  const host=el("players");
  ui.players.forEach(({video})=>{video.removeAttribute("src");video.load();});
  host.replaceChildren();
  const list=ui.original?["original"]:ui.zoom?[ui.zoom]:cameras;
  host.classList.toggle("full",list.length===1);
  ui.players=[];
  for(const camera of list){
    if(!ui.data.media.includes(camera))continue;
    const figure=make("figure"),label=make("figcaption",names[camera]),pane=make("div");
    pane.className="pane";
    const video=make("video"),canvas=make("canvas");
    video.preload="metadata";video.muted=true;video.playsInline=true;video.playbackRate=Number(el("rate").value);
    video.src=(camera==="original"&&ui.raw)?ui.raw.url:"/media/"+camera;canvas.width=864;canvas.height=486;
    video.addEventListener("play",()=>{if(camera==="original"&&ui.raw?.sha256)ui.viewed.add(ui.raw.start);});
    video.addEventListener("error",()=>{el("mediaMessage").textContent=names[camera]+"을 열 수 없습니다. 영상 경로나 코덱을 확인하세요.";});
    label.addEventListener("click",()=>{if(camera!=="original"){ui.zoom=ui.zoom?null:camera;players(getTime());}});
    pane.append(video,canvas);figure.append(label,pane);host.append(figure);
    ui.players.push({camera,video,canvas});
  }
  el("zoom").textContent=ui.zoom?names[ui.zoom]:"세 화면";
  el("mode").textContent=ui.original?"보정 화면":"원본 화면";
  el("mode").setAttribute("aria-pressed",ui.original);
  el("mediaMessage").textContent=ui.original?"원본 보기에서는 보정 좌표의 대상·검출 표시를 숨깁니다.":"";
  if(!ui.players.length)el("mediaMessage").textContent="이 모드의 영상이 아직 등록되지 않았습니다.";
  seek(at);
}
function draw(){
  const m=master();
  const t=getTime();
  if(m?.readyState){
    el("scrub").value=t;
    el("clock").value=format(t);
  }
  for(const {video,camera,canvas} of ui.players){
    if(m&&m!==video&&!m.paused&&video.readyState>=2&&Math.abs(video.currentTime-t)>.28)video.currentTime=t;
    const ctx=canvas.getContext("2d");
    ctx.clearRect(0,0,864,486);
    if(ui.original||!ui.case)continue;
    const marks=ui.case.targets.filter(x=>x.camera===camera);
    if(el("paths").checked&&marks.length){
      const groups=new Map();
      for(const r of marks){const id=r.track||"unlinked";
        if(!groups.has(id))groups.set(id,[]);
        groups.get(id).push(r);
      }
      for(const [id,points] of groups){
        if(id==="unlinked"||points.length<2)continue;
        ctx.beginPath();
        points.sort((a,b)=>a.at-b.at).forEach((p,i)=>{
          const [x,y,r,b]=p.box; const a=(x+r)*432, z=(y+b)*243;
          if(i===0)ctx.moveTo(a,z);else ctx.lineTo(a,z);
        });
        ctx.strokeStyle="#91d5f3";ctx.lineWidth=3;ctx.stroke();
      }
    }
    if(el("boxes").checked){
      const tick=Math.round(t*5)*2;
      for(const p of ui.boxes[tick]?.[cameras.indexOf(camera)]||[]){
        if(!p)continue;
        ctx.strokeStyle="rgba(187,222,255,.85)";ctx.lineWidth=1.5;
        ctx.strokeRect(p[0]*864,p[1]*486,(p[2]-p[0])*864,(p[3]-p[1])*486);
      }
    }
    if(el("target").checked){
      const present=marks.filter(x=>Math.abs(x.at-t)<=.38);
      present.forEach(p=>{
        const [x,y,r,b]=p.box;
        ctx.strokeStyle="#0c2015";ctx.lineWidth=6;ctx.strokeRect(x*864,y*486,(r-x)*864,(b-y)*486);
        ctx.strokeStyle="#f5db75";ctx.lineWidth=3;ctx.strokeRect(x*864,y*486,(r-x)*864,(b-y)*486);
      });
    }
  }
  requestAnimationFrame(draw);
}
function body(status){
  const answer={};
  el("questions").querySelectorAll("input:checked").forEach(b=>{answer[b.name]=b.value;});
  return {status,answer,mode:el("workset").value,confidence:el("confidence").value,note:el("note").value,viewed_original_segments:[...ui.viewed]};
}
function persist(status){
  if(!ui.case)return Promise.resolve();
  clearTimeout(ui.draftTimer);
  const id=ui.case.id,payload=body(status);
  ui.dirty=false;
  const run=ui.pendingSave.catch(()=>{}).then(async()=>{
    const answer=await api("/api/answer/"+id,payload);
    ui.statuses[id]=answer.status;
    if(status==="completed"){
      const next=await api("/api/index");
      setIndex(next);
    }
    if(ui.case?.id===id){
      showError(status==="completed"?"판정을 제출했습니다.":status==="deferred"?"나중에 확인할 사례로 저장했습니다.":"변경 내용을 자동 저장했습니다.");
      el("compare").hidden=answer.status!=="completed";
    }
    if(status==="completed"||status==="deferred")ui.seen.add(id);
    refresh();
    if(status==="completed"||status==="deferred")pollFocus();
  });
  ui.pendingSave=run;
  run.catch(err=>{ui.dirty=true;showError(err.message);});
  return run;
}
function queueDraft(){
  ui.dirty=true;clearTimeout(ui.draftTimer);
  ui.draftTimer=setTimeout(()=>persist("draft"),400);
}
function options(caseData){
  const field=el("questions");
  field.replaceChildren();
  const existing=caseData.answer?.staged||caseData.answer;
  for(const type of caseData.questions){
    const group=make("fieldset");
    group.append(make("legend",types[type]||type));
    for(const value of ui.data.questions[type]){
      const label=make("label"),input=make("input");
      input.type="radio";input.name=type;input.value=value;
      input.checked=existing?.answer?.[type]===value;
      input.addEventListener("change",queueDraft);
      label.append(input,document.createTextNode(" "+value));
      group.append(label);
    }
    field.append(group);
  }
  const hidden=Object.entries(caseData.classes).filter(([k,v])=>!caseData.questions.includes(k)&&["reusable","unobservable"].includes(v));
  const policy=el("casePolicy");
  policy.textContent=hidden.map(([k,v])=>types[k]+" · "+(v==="unobservable"?"영상으로 판단 불가":caseData.question_aliases[k]?"같은 관측의 대표 질문":"기존 답변 활용")).join(" / ");
  for(const [question,id] of Object.entries(caseData.question_aliases)){
    if(caseData.questions.includes(question))continue;
    const button=make("button",types[question]+" 대표 질문 열기");
    button.onclick=async()=>{
      if(ui.dirty)try{await persist("draft");}catch{return;}
      setContinuous(false);el("workset").value="archive";localStorage.setItem("rvWorkset","archive");
      el("filter").value="all";await load(id);
    };
    policy.append(button);
  }
  el("submit").disabled=caseData.questions.length===0;
  el("defer").disabled=caseData.questions.length===0;
  el("note").value=existing?.note||"";
  el("confidence").value=existing?.confidence||"";
  el("compare").hidden=caseData.answer?.status!=="completed";
  el("prior").hidden=true;el("prior").textContent="";
}
async function load(id,keepPlayback=false){
  const token=++ui.loadToken;
  ui.loading=true;
  try{
    if(ui.dirty)await persist("draft");
    const c=await api("/api/case/"+id+"?mode="+el("workset").value);
    if(token!==ui.loadToken)return;
    ui.case=c;ui.dirty=false;ui.opened=Date.now();ui.boxes={};ui.viewed.clear();
    localStorage.setItem(el("workset").value==="focus"?"rvFocusCurrent":"rvCurrent",id);
    el("title").textContent=(c.focus?"이동 사건 "+c.focus.number+" · ":"")+format(c.time)+" · "+c.id;
    el("window").textContent=format(c.start)+"–"+format(c.end)+" · "+(c.focus?.hint||c.cameras.map(k=>names[k]).join(", ")||"세 화면");
    el("segments").replaceChildren();
    const segments=c.focus&&el("workset").value==="focus"?c.focus.anchors.map(t=>({start:t})):c.segments;
    for(const [i,segment] of segments.entries()){
      const b=make("button","장면 "+(i+1)+" · "+format(segment.start));
      b.addEventListener("click",()=>seek(segment.start));el("segments").append(b);
    }
    showError("");options(c);
    if(!keepPlayback)players(c.start);
    refresh();
    api("/api/boxes/"+id).then(x=>{if(ui.case?.id===id)ui.boxes=x;}).catch(()=>{});
  }catch(err){showError(err.message);}
  finally{if(token===ui.loadToken)ui.loading=false;}
}
function refresh(){
  const all=ui.data.cases;
  const workset=el("workset").value;
  const relevant=all.filter(q=>workset==="focus"?q.focus:workset==="archive"?true:Object.values(q.classes).includes(workset));
  const filter=el("filter").value, type=el("filterType").value;
  const focusItems=all.filter(q=>q.focus);
  const focusDone=focusItems.filter(q=>ui.statuses[q.id]==="completed"&&!Object.values(q.classes).includes("required")).length;
  el("progress").textContent="우선 이동 사건 "+focusDone+" / "+focusItems.length+" 완료 · 전체 보관 "+all.length+"개";
  const numbers=ui.data.plan.questions;
  el("planCounts").textContent="질문 기준 · 필수 "+numbers.required+" · 선택 "+numbers.optional+" · 재사용 "+numbers.reusable+" · 영상 판단 불가 "+numbers.unobservable;
  const typed=relevant.filter(q=>!type||q.questions.includes(type));
  el("typeProgress").textContent=(type?types[type]:"전체 유형")+" · "+
    typed.filter(q=>ui.statuses[q.id]==="completed").length+" / "+typed.length+" 완료";
  ui.order=typed.filter(q=>{
    if(filter==="all"||workset==="reusable"||workset==="unobservable")return true;
    const pending=workset==="focus"?Object.values(q.classes).includes("required"):
      workset==="optional"?Object.values(q.classes).includes("optional"):ui.statuses[q.id]!=="completed"||Object.values(q.classes).some(v=>v==="optional"||v==="required");
    return filter==="open"?pending:filter==="completed"?!pending&&ui.statuses[q.id]==="completed":ui.statuses[q.id]===filter;
  }).sort((a,b)=>workset==="focus"?a.focus.number-b.focus.number:
    el("order").value==="priority"?(b.priority-a.priority||a.time-b.time):a.time-b.time);
  const target=el("list");
  target.replaceChildren();
  for(const q of ui.order){
    const status=ui.statuses[q.id];
    const label=[q.focus?"사건 "+q.focus.number:"",format(q.time),q.questions.map(x=>types[x]).slice(0,2).join(" · "),status==="deferred"?"보류":status==="completed"?"완료":""].filter(Boolean).join("  ");
    const b=make("button",label);
    if(q.id===ui.case?.id)b.setAttribute("aria-current","true");
    b.addEventListener("click",()=>load(q.id,ui.continuous));target.append(b);
  }
  if(!ui.order.length)target.append(make("p","이 조건의 사례가 없습니다."));
}
function relative(step){
  const i=ui.order.findIndex(x=>x.id===ui.case?.id);
  const item=ui.order[i<0?0:i+step];
  if(item)load(item.id,ui.continuous);
}
function frame(step){
  pause();
  seek(getTime()+step/(ui.original?30:2));
}
function pollFocus(){
  if(!ui.continuous||ui.loading||ui.dirty||master()?.paused)return;
  if(ui.case?.focus&&ui.seen.has(ui.case.id)===false&&getTime()<=ui.case.focus.end+8)return;
  const now=getTime();
  const next=ui.timeline.find(q=>Object.values(q.classes).includes("required")&&
    q.focus.start<=now&&q.focus.end+8>=now&&!ui.seen.has(q.id)&&ui.statuses[q.id]!=="deferred");
  if(next&&next.id!==ui.case?.id)load(next.id,true);
}
function setContinuous(value){
  ui.continuous=value;
  el("continuous").setAttribute("aria-pressed",String(value));
  el("continuous").textContent=value?"연속 검증 종료":"전체 연속 검증";
}
function setup(){
  setInterval(pollFocus,250);
  el("continuous").onclick=async()=>{
    if(ui.continuous){setContinuous(false);return;}
    if(ui.dirty)try{await persist("draft");}catch{return;}
    el("workset").value="focus";localStorage.setItem("rvWorkset","focus");
    ui.original=false;ui.zoom=null;ui.rawToken++;
    ui.case=null;ui.seen.clear();el("title").textContent="전체 영상 연속 검증";
    el("window").textContent="이동 사건 구간에 도달하면 질문을 표시합니다.";
    el("questions").replaceChildren();el("segments").replaceChildren();el("casePolicy").textContent="";
    el("note").value="";el("confidence").value="";el("submit").disabled=true;el("defer").disabled=true;
    el("compare").hidden=true;el("prior").hidden=true;showError("");
    setContinuous(true);players(0);refresh();await toggle();
  };
  el("workset").onchange=async()=>{
    const selected=el("workset").value;
    const previous=localStorage.getItem("rvWorkset")||"focus";
    if(ui.dirty){
      el("workset").value=previous;
      try{await persist("draft");}catch{return;}
      el("workset").value=selected;
    }
    setContinuous(false);localStorage.setItem("rvWorkset",selected);refresh();
    const remembered=localStorage.getItem(selected==="focus"?"rvFocusCurrent":"rvCurrent");
    const first=ui.order.find(q=>q.id===remembered)||ui.order[0];
    if(first)await load(first.id);
    else{pause();ui.case=null;el("questions").replaceChildren();el("casePolicy").textContent="";el("title").textContent="해당 범위에 사례가 없습니다.";el("compare").hidden=true;el("prior").hidden=true;el("submit").disabled=true;el("defer").disabled=true;}
  };
  el("mode").onclick=()=>{
    if(!ui.data.media.includes("original")){el("mediaMessage").textContent="원본 브라우저용 영상이 아직 등록되지 않았습니다.";return;}
    const at=getTime();ui.original=!ui.original;if(!ui.original)ui.rawToken++;players(at);
  };
  el("zoom").onclick=()=>{const t=getTime();ui.original=false;ui.rawToken++;const i=ui.zoom?cameras.indexOf(ui.zoom)+1:0;ui.zoom=cameras[i]||null;players(t);};
  el("play").onclick=toggle;
  el("back").onclick=()=>frame(-1);
  el("forward").onclick=()=>frame(1);
  el("jump").onclick=()=>{if(ui.case)seek(ui.case.time);};
  el("rate").onchange=()=>ui.players.forEach(p=>{p.video.playbackRate=Number(el("rate").value);});
  el("scrub").oninput=()=>seek(el("scrub").value);
  el("prev").onclick=()=>relative(-1);el("next").onclick=()=>relative(1);
  for(const name of ["filter","filterType","order"])el(name).onchange=refresh;
  el("confidence").onchange=queueDraft;el("note").oninput=queueDraft;
  el("defer").onclick=()=>persist("deferred").catch(()=>{});
  el("submit").onclick=async()=>{
    if(!ui.case)return;
    const wasNew=ui.statuses[ui.case.id]!=="completed";
    try{await persist("completed");if(wasNew){ui.doneInSession++;ui.reviewSeconds+=(Date.now()-ui.opened)/1000;}}catch{}
  };
  el("compare").onclick=async()=>{
    try{
      const prior=await api("/api/prior/"+ui.case.id);
      el("prior").textContent=JSON.stringify(prior,null,2);el("prior").hidden=false;
    }catch(err){showError(err.message);}
  };
  window.addEventListener("pagehide",()=>{
    localStorage.setItem("parkingReviewElapsedMs",String(previousReviewMs+Date.now()-ui.session));
    if(ui.dirty&&ui.case) navigator.sendBeacon("/api/answer/"+ui.case.id,
        new Blob([JSON.stringify(body("draft"))],{type:"application/json"}));
  });
  document.addEventListener("keydown",e=>{
    if((e.ctrlKey||e.metaKey)&&e.key==="Enter"){e.preventDefault();el("submit").click();return;}
    if(e.target.matches("input,textarea,select,button")||!ui.case)return;
    if(e.code==="Space"){e.preventDefault();toggle();}
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();frame(e.key==="ArrowRight"?1:-1);}
    if(e.key.toLowerCase()==="j")relative(-1);
    if(e.key.toLowerCase()==="k")relative(1);
    if(/^[1-9]$/.test(e.key)){
      const group=Array.from(el("questions").querySelectorAll("fieldset")).find(f=>!f.querySelector("input:checked"));
      const b=group?.querySelectorAll("input")[Number(e.key)-1];if(b)b.click();
    }
  });
  setInterval(()=>{
    const avg=ui.doneInSession?ui.reviewSeconds/ui.doneInSession:NaN;
    const here=(Date.now()-ui.opened)/1000;
    const total=previousReviewMs+Date.now()-ui.session;
    localStorage.setItem("parkingReviewElapsedMs",String(total));
    el("timing").textContent="전체 경과 "+duration(total/1000)+" · 현재 사례 "+duration(here)
        +" · 현재 사례 예상 "+duration(Math.max(0,avg-here))
        +" · 전체 남은 예상 "+duration(avg*ui.order.length);
  },1000);
}
function setIndex(index){
  ui.data=index;ui.statuses=index.statuses;
  ui.timeline=index.cases.filter(q=>q.focus).sort((a,b)=>a.focus.number-b.focus.number);
}
(async()=>{
  try{
    setIndex(await api("/api/index"));
    const filter=el("filterType");
    const every=make("option","모든 유형");every.value="";filter.append(every);
    for(const [value,label] of Object.entries(types)){const opt=make("option",label);opt.value=value;filter.append(opt);}
    el("workset").value=localStorage.getItem("rvWorkset")||(ui.data.plan.focus_events?"focus":"archive");
    setup();refresh();requestAnimationFrame(draw);
    const remembered=localStorage.getItem(el("workset").value==="focus"?"rvFocusCurrent":"rvCurrent");
    if(el("workset").value==="archive"&&ui.statuses[remembered]==="completed"){
      el("filter").value="all";refresh();
    }
    const first=ui.order.find(x=>x.id===remembered)||ui.order[0];
    if(first)await load(first.id);
  }catch(err){el("progress").textContent=err.message;}
})();
