# antes/despues por tiempo: python3 b4_ad.py salida antes despues x0 y0 x1 y1 esc cuadros_del_antes...
import sys,numpy as np;from PIL import Image,ImageDraw
o,a,b=sys.argv[1:4];x0,y0,x1,y1=map(int,sys.argv[4:8]);k=float(sys.argv[8]);F=[int(v) for v in sys.argv[9:]]
def lee(r):
    im=Image.open(r);L=[];t=[0]
    for i in range(im.n_frames):
        im.seek(i);L.append(im.convert('RGBA'));t.append(t[-1]+im.info['duration'])
    return L,t
A,ta=lee(a);B,tb=lee(b)
def caja(x,txt):
    x=x.crop((x0,y0,x1,y1)).resize((int((x1-x0)*k),int((y1-y0)*k)),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);d=ImageDraw.Draw(q);d.rectangle((0,0,70,13),fill=(255,255,255));d.text((2,1),txt,fill=(0,0,0));return q.convert('RGB')
W,H=int((x1-x0)*k),int((y1-y0)*k);G=Image.new('RGB',(W*len(F),H*2+6),'red')
for j,i in enumerate(F):
    t=(ta[i]+ta[i+1])/2;m=max(q for q in range(len(B)) if tb[q]<=t)
    G.paste(caja(A[i],f'antes c{i}'),(j*W,0));G.paste(caja(B[m],f'despues c{m}'),(j*W,H+6))
G.save(o)
