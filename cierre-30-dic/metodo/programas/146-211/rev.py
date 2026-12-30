# rev.py salida ruta... : 20 momentos, oscuro y claro; imprime salto, cuadros y peso
import sys,os,numpy as np;from PIL import Image,ImageDraw
from concurrent.futures import ProcessPoolExecutor
def uno(r):
    im=Image.open(r);n=im.n_frames;S=Image.new('RGB',(2000,540));p=None;d=[];q=set(round(j*n/20) for j in range(20));k=0;tot=0
    for i in range(n):
        im.seek(i);x=im.convert('RGBA');tot+=im.info['duration'];a=np.asarray(x.resize((140,188))).astype(int);a=a[...,:3]*a[...,3:]//255
        if p is None:f0=a
        else:d.append(abs(a-p).mean())
        p=a
        if i in q:
            t=x.resize((200,int(200*x.height/x.width)));b=Image.new('RGBA',(200,269),(205,)*3+(255,) if k%2 else (24,24,26,255));b.alpha_composite(t);S.paste(b.convert('RGB'),(k%10*200,k//10*270));k+=1
    d.append(abs(f0-p).mean());ImageDraw.Draw(S).text((5,5),os.path.basename(r),fill=(255,200,0));return S,f'{os.path.basename(r)} {im.size} n{n} {tot}ms salto max/med {max(d)/np.median(d):.1f} cierre/med {d[-1]/np.median(d):.1f} {os.path.getsize(r)//1000}KB'
if __name__=='__main__':
    with ProcessPoolExecutor(4) as e:R=list(e.map(uno,sys.argv[2:]))
    G=Image.new('RGB',(2000,540*len(R)))
    for i,(s,t) in enumerate(R):G.paste(s,(0,540*i));print(t)
    G.save(sys.argv[1],quality=88)
