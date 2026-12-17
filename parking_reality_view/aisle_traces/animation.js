function move(t){
 const data=study[0].options[option].track;
 let svg='';
 const u=Math.min(74,t),x=a=>57+(a-2)*16.25, y=b=>95+b*20;
 const color=option===1?'#ffc07e':'#68e7d0';
 const line=(a,b,c,d,s,w,dash='')=>'<path d="M'+a+' '+b+'L'+c+' '+d+'" fill="none" stroke="'+s+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'" stroke-linecap="round"/>';
 const label=(x,y,msg,fill,size=20)=>'<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="'+size+'" font-weight="bold" fill="'+fill+'">'+msg+'</text>';
 const car=(a,b,angle)=>'<g transform="translate('+a+' '+b+') rotate('+angle+')"><use href="#car" x="-35" y="-21" width="70" height="42"/></g>';
 svg+='<rect x="14" y="41" width="692" height="105" rx="16" fill="#233854"/>';
 svg+=line(36,95,684,95,'#7894ab',2,'8 12');
 for(let i=-2;i<3;i++){
   const left=x(28)+i*74-34;
   svg+='<path d="M'+left+' 197v108h68V197" stroke="#486688" stroke-width="3" fill="none"/>';
 }
 svg+=label(129,26,'가상 통과 경로','#e2f0fc',21);
 svg+=label(523,181,'정차 위치','#cee6fb',19);
 svg+=line(x(2),95,x(2+.5*u),95,'#8ae7ff',4);
 svg+=line(x(28),y(2),x(28),y(2+.32*Math.min(18,u)),'#ffd38f',4);
 if(option!==0){
   const m=option===1?data.K:data.T;
   for(let a=2;a<=39;a++){
     svg+='<circle cx="'+x(a)+'" cy="133" r="5.2" fill="'+(m.road.includes(a)?color:'#536681')+'"/>';
   }
   svg+='<rect x="'+(x(28)-31)+'" y="200" width="62" height="102" rx="7" fill="none" stroke="'+(m.rest?'#ff9f68':'#68e7d0')+'" stroke-width="4"/>';
   svg+=label(175,226,m.rest?'정차점도 통행 표시':'정차점은 미확인',color,22);
   svg+=label(175,265,m.road.length+' / 38 지점',color,27);
 }else{
   svg+=label(175,226,'한 대는 통과하고','#f1f7ff',22);
   svg+=label(175,264,'한 대는 멈춘다','#f1f7ff',22);
 }
 svg+=car(x(2+.5*u),95,0)+car(x(28),y(2+.32*Math.min(18,u)),90);
 svg+=label(360,363,['선은 차량 중심의 이동','주황 점은 이동으로 덮인 위치','초록 점은 양쪽 이동이 확인된 위치'][option],'#edf9ff',23);
 el('trace').innerHTML=svg;
 el('position').textContent=['두 차량','짧은 이동','통과 근거'][option];
 el('status').textContent=option===0?'가상의 15초 경로':'점은 15초 전체의 판정';
 el('status').style.color='#ebf8ff';
 el('scrub').value=t;
}
