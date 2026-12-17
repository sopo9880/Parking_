function move(t){
 const data=study[0].options[option].track;
 let svg='';
 const weight=x=>Math.max(0,Math.min(1,x));
 const x=i=>59+i*60.2;
 const y=j=>48+j*82;
 const shape=(u,v,w,h,fill,stroke,extra='')=>'<rect x="'+(u-w/2)+'" y="'+(v-h/2)+'" width="'+w+'" height="'+h+'" rx="8" fill="'+fill+'" stroke="'+stroke+'" stroke-width="2" '+extra+'/>';
 const label=(u,v,text,color,size=21)=>'<text x="'+u+'" y="'+v+'" fill="'+color+'" text-anchor="middle" font-size="'+size+'" font-weight="bold">'+text+'</text>';
 if(option===2){
   svg+='<g opacity="'+weight((t-33)/12)+'">'+shape(x(5),170,51,322,'#143528','#74e2bf');
   svg+='<path d="M360 282V54 M348 66L360 53L372 66" stroke="#83ebc8" stroke-width="3" fill="none" stroke-dasharray="10 7"/>';
   svg+='</g>';
 }
 for(let c=0;c<44;c++){
   const u=x(c%11),v=y(Math.floor(c/11));
   const seen=data.O.includes(c), added=data.R.includes(c), gone=added&&!data.V.includes(c);
   if(seen){
    svg+='<g opacity="'+weight(.34+(t-c%11*1.35)/16)+'" transform="translate('+u+' '+v+') rotate(-90)"><use href="#car" x="-36" y="-21" width="72" height="42"/></g>';
   }else if(option!==0&&added){
    const opacity=weight((t-12-c%11*2)/13)*(option===2&&gone?1-weight((t-40)/18):1);
    svg+='<g opacity="'+opacity+'">'+shape(u,v,42,68,'#453945','#ffd285','stroke-dasharray="5 4"')+label(u,v+10,'?', '#ffd285',31)+'</g>';
   }else if(option===0&&added){
    svg+=shape(u,v,42,68,'none','#52716c','stroke-dasharray="2 7"');
   }
 }
 const u=25+660*weight(t/62);
 if(t<70){
   svg+='<path d="M'+u+' 8V329" stroke="#77e7cd" opacity="'+weight((70-t)/9)+'" stroke-width="3"/>';
 }
 svg+=label(360,374,['직접 관측 35개   ·   나머지는 모름','추정 9곳   ·   실제 통로도 4곳 포함','추정 5곳   ·   가운데 열의 4곳은 보류'][option],'#eafff6',24);
 el('trace').innerHTML=svg;
 el('position').textContent='설명용   /   '+['입력','줄의 간격','다른 줄 대조'][option];
 el('status').textContent='밝은색 차는 관측, 점선은 미확인';
 el('status').style.color='#eff4ff';
 el('scrub').value=t;
}
