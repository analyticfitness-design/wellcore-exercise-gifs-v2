// Graba la hoja «Demostración» con la actual (1) y la nueva (2), cuadro por cuadro a 24 por segundo.
const {chromium}=require('playwright'),fs=require('fs');(async()=>{const b=await chromium.launch(),D=process.argv[2];
const act=JSON.parse(fs.readFileSync(D+'/act.json'));await Promise.all(['actual-osc','nuevo-osc','actual-cla','nuevo-cla'].map(async n=>{
 const p=await b.newPage({viewport:{width:414,height:896},deviceScaleFactor:2});await p.goto('http://localhost:8123/'+n+'.html');fs.mkdirSync(D+'/'+n,{recursive:true});
 const nu=n.startsWith('nuevo'),N=nu?96:act.length;await p.evaluate(async([nu,N])=>{window.F=[];for(let i=0;i<N;i++){const m=new Image();m.src=nu?`/n/${String(i<=48?i:96-i).padStart(2,'0')}.png`:`/a/${i}.png`;await m.decode();F.push(m.src)}},[nu,N]);
 for(let i=0;i<N;i++){await p.evaluate(async i=>{const a=document.querySelector('#ani');a.src=F[i];await a.decode();await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))},i);await p.screenshot({path:`${D}/${n}/${i}.jpg`,type:'jpeg',quality:95})}}));await b.close()})()
