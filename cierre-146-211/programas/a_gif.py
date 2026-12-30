"""Pasa los .webp aprobados a .gif sin titileo: python3 a_gif.py CARPETA_WEBP CARPETA_GIF"""
import sys,io,numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
A=sys.argv[1].rstrip('/')+'/';O=sys.argv[2].rstrip('/')+'/' # carpeta con los .webp aprobados y carpeta de salida
def uno(s):
    o=Image.open(f'/root/w/aud/g/{s}.webp');w=Image.open(A+s+'.webp');P=[];D=[]
    fr=[]
    for i in range(w.n_frames): w.seek(i);fr.append(w.convert('RGBA'));D.append(w.info['duration'])
    do=[]
    for i in range(o.n_frames): o.seek(i);o.load();do.append(o.info['duration'])
    # paleta única para que no titile
    h=[f.resize((f.width//3,f.height//3)) for f in fr[::max(1,len(fr)//8)]];m=Image.new('RGB',(h[0].width,h[0].height*len(h)),(120,90,70))
    for i,x in enumerate(h): m.paste(x.convert('RGB'),(0,i*x.height),x)
    pal=m.quantize(255,method=Image.MEDIANCUT,dither=0)
    for f in fr:
        a=np.array(f)[...,3];r=Image.new('RGB',f.size,(40,40,40));r.paste(f.convert('RGB'),(0,0),Image.fromarray(((a>127)*255).astype('uint8')))
        q=np.array(r.quantize(palette=pal,dither=Image.Dither.FLOYDSTEINBERG));q[a<=127]=255;z=Image.fromarray(q,'P');p=pal.getpalette()[:765];z.putpalette(p+[0]*(768-len(p)));P.append(z)
    P[0].save(O+s+'.gif',save_all=True,append_images=P[1:],duration=[int(round(d/10)*10) for d in D],loop=0,transparency=255,disposal=2,background=255,optimize=False)
    g=Image.open(O+s+'.gif');return s,w.size==o.size,len(fr),o.n_frames,D==do,sum(D),sum(do),g.n_frames,round(len(open(O+s+'.gif','rb').read())/1e6,1)
if __name__=='__main__':
    import os;os.makedirs(O,exist_ok=True);L=sorted(x[:-5] for x in os.listdir(A) if x.endswith('.webp'))
    with ProcessPoolExecutor(4) as X:
        for r in X.map(uno,L): print(*r)
    S=Image.new('RGB',(20*170,2*228),(17,17,20))
    for i,s in enumerate(L):
        for j,p in enumerate((A+s+'.webp',O+s+'.gif')):
            w=Image.open(p);w.seek(w.n_frames//2);a=w.convert('RGBA').resize((170,228));S.paste(a,(i*170,j*228),a)
    S.save('comparar-gif.png')
