# amplia con gamma (para ver negro sobre negro): b3_g.py salida ruta:cuadro:x0:y0:x1:y1 ...
import sys,numpy as np;from PIL import Image,ImageDraw
S=[]
for a in sys.argv[2:]:
    r,f,*b=a.split(':');b=list(map(int,b));im=Image.open(r);im.seek(int(f));x=np.asarray(im.convert('RGBA')).astype(np.float32)/255;e=x.shape[1]/560
    c=x[...,:3]**.42*x[...,3:]+np.array([.5,.8,.5])*(1-x[...,3:]);t=Image.fromarray((c*255).astype(np.uint8)[int(b[1]*e):int(b[3]*e),int(b[0]*e):int(b[2]*e)]);k=900/(b[3]-b[1]);t=t.resize((int((b[2]-b[0])*k),900),3);d=ImageDraw.Draw(t)
    for v in range(b[0]//10*10,b[2],10):d.line([((v-b[0])*k,0),((v-b[0])*k,900)],fill=(0,0,255) if v%50 else (255,0,0));d.text(((v-b[0])*k,0),str(v),fill=(255,255,0))
    for v in range(b[1]//10*10,b[3],10):d.line([(0,(v-b[1])*k),(t.width,(v-b[1])*k)],fill=(0,0,255));d.text((0,(v-b[1])*k),str(v),fill=(255,255,0))
    S.append(t)
G=Image.new('RGB',(sum(q.width for q in S),900));X=0
for q in S:G.paste(q,(X,0));X+=q.width
G.save(sys.argv[1],quality=90)
