function forecastMark(clip,i,P,disk,path,c,badge){
 const which=Number($('horizon').value);
 if(which<0)return;
 const p=clip.forecast[i][which];
 const field=clip.model*2;
 if(!p){
   badge(758,18,'Outside forecast',246,'#647789');
   return;
 }
 const predicted=P(p[field]/1000,.018,p[field+1]/1000);
 const actual=P(p[4]/1000,.018,p[5]/1000);
 const gap=Math.hypot(p[field]-p[4],p[field+1]-p[5])/10;
 if(predicted&&actual){
   path([predicted,actual],'#ffffffd0',7);
   c.save();c.setLineDash([8,6]);path([predicted,actual],'#592481',4);c.restore();
 }
 disk(actual,10,'#09c5bc','#103b48',3);
 disk(predicted,17,'#be79fa21','#fff',8);
 disk(predicted,17,'#be79fa21','#8a33c5',5);
 badge(809,18,Math.round(gap)+' cm error',195,'#572478');
}
