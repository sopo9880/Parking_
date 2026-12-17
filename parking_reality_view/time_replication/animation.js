function move(t){
 const ex=study[0].options[option].track;
 let drawing='';
 const tag=(x,y,s,c,z=19,where='middle')=>'<text text-anchor="'+where+'" font-size="'+z+'" x="'+x+'" y="'+y+'" fill="'+c+'" font-weight="bold">'+s+'</text>';
 const rule=(x,y,u,v,c,w=2,d='')=>'<path d="M'+x+' '+y+' L'+u+' '+v+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round" stroke-dasharray="'+d+'"/>';
 const car=(x,y)=>'<use href="#car" x="'+(x-25)+'" y="'+(y-15)+'" width="50" height="30"/>';
 const n=Math.min(1,t/81);
 function windowPanel(y,late){
   const color=late&&option!==0?'#ffb389':'#79edcd';
   const noCar=late&&option===2;
   const first=ex.first;
   const lag=late?ex.second:ex.first;
   const x=170+n*476;
   const shift=late?(lag-first)*476/27:0;
   drawing+='<rect x="10" y="'+y+'" width="700" height="151" fill="#203451" rx="16"/>';
   drawing+=tag(34,y+34,late?'후속 관측':'첫 제안','#eaf5ff',20,'start');
   drawing+=tag(682,y+34,noCar?'이동 없음':'시차 +'+lag+'틱',color,20,'end');
   for(let k=0;k<2;k++){
     const py=y+69+k*51,col=k?color:'#82d5ff',px=k?x-shift:x;
     drawing+=tag(50,py+6,k?'B':'A',col);
     drawing+=rule(100,py,677,py,'#90aac8',1.5,'4 7');
     if(k&&noCar){
       drawing+=tag(330,py-6,'관측 근거 없음',color,17);
     }else if(px>=170){
       drawing+=rule(170,py,px,py,col,3);
       drawing+=car(px,py);
     }
   }
   drawing+=rule(x,y+87,x,y+139,'#70dfff',1.8,'3 6');
   if(late&&option===1&&n>.34){
      drawing+=rule(x-shift,y+93,x,y+93,color,2);
      drawing+=tag(x-shift*.5,y+88,'6틱',color,16);
   }
 }
 windowPanel(8,false);
 windowPanel(177,true);
 drawing+=tag(360,370,['같은 시차 · 두 구간 모두 통과','중간에 1.2초 차이 · 승인 보류','두 번째 근거가 없어 승인 보류'][option],'#effdff',22);
 el('trace').innerHTML=drawing;
 el('position').textContent='첫 제안 +'+ex.first+'틱으로 비교';
 el('status').textContent=['시계 유지','시계 급변','관측 공백'][option];
 el('status').style.color='#f1fbff';
 el('scrub').value=t;
}
