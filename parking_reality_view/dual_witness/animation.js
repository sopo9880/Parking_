function move(t){
 const h=study[0].options[option].track;
 let svg='';
 const label=(x,y,s,c,z=19)=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="middle" font-weight="bold" font-size="'+z+'">'+s+'</text>';
 const path=(x,y,u,v,c,width=2,dash='')=>'<path d="M'+x+' '+y+'L'+u+' '+v+'" stroke="'+c+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'" fill="none" stroke-linecap="round"/>';
 const car=(x,y)=>'<use href="#car" x="'+(x-29)+'" y="'+(y-18)+'" width="58" height="36"/>';
 const ix=Math.max(0,Math.min(39,(t-6)/2));
 const row=(k,y,color)=>{
   svg+='<rect x="11" y="'+y+'" width="698" height="136" rx="12" fill="#182c43"/>';
   svg+=label(57,y+73,k?'B':'A',color,26);
   let lag=k&&option===0?h.lag:0;
   let f=Math.max(0,ix-lag);
   for(let j=0;j<11;j++){
     if(j%5===2)continue;
     const u=118+j*55.7;
     svg+='<rect x="'+u+'" y="'+(y+8)+'" width="16" height="28" fill="'+color+'" opacity=".63" rx="5"/>';
   }
   const py=y+77+(k&&option===2?32:0);
   const px=133+f*13.5;
   svg+=path(101,y+77,682,y+77,'#58738f',1.8,'6 7');
   svg+=path(133,py,px,py,color,4);
   svg+=car(px,py);
   if(k&&option===2)svg+=label(263,y+65,'다른 경로','#ffba94',18);
   return px;
 };
 const a=row(0,12,'#8be4ff'),b=row(1,186,option===1?'#6ff2bf':'#ffc184');
 svg+=path(a,108,a,238,option===1?'#62e6bf':'#ffc184',2,'5 6');
 if(option===0)svg+=path(b,244,b,174,'#ffc184',2,'5 6');
 svg+=label(360,371,['같은 표시 시각 · 움직인 위치는 다름','B에서 '+h.lag+'틱 뒤를 비교 · '+h.hits+'시각 일치','정차 배열은 같아도 이동 일치 '+h.wrong+'건'][option],'#effaff',23);
 el('trace').innerHTML=svg;
 el('position').textContent='두 화면을 정렬한 뒤 비교';
 el('status').textContent=['시계 미보정','시계 보정','다른 이동 기록'][option];
 el('status').style.color='#ecf8ff';
 el('scrub').value=t;
}
