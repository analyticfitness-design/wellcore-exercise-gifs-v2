"""Hoja de 20 momentos en oscuro y claro, y medida del salto al repetir: python3 hoja20.py CARPETA slug... Los originales van en /root/w/aud/g/ (cambia la ruta si hace falta)."""
import sys;from PIL import Image,ImageDraw
import numpy as np
R=sys.argv[1];L=sys.argv[2:]
import concurrent.futures as cf
def one(k):
    T=[]
    for s in L[k*2:k*2+2]:
        im=Image.open(f'{R}/{s}.webp');n=im.n_frames;ix=[round(j*(n)/20) for j in range(20)]
        S=Image.new('RGB',(2000,600),(205,205,205))
        for j,i in enumerate(ix):
            im.seek(min(i,n-1));x=im.convert('RGBA');bg=(205,)*3+(255,) if j%2 else (24,24,26,255)
            h=300;w=int(x.width*h/x.height)
            if w>200:w=200;h=int(x.height*200/x.width)
            x=x.resize((w,h));q=Image.new('RGBA',(200,300),bg);q.alpha_composite(x,((200-w)//2,0));S.paste(q.convert('RGB'),(j%10*200,j//10*300))
        # saltos
        p=None;d=[]
        for i in range(n):
            im.seek(i);a=np.asarray(im.convert('RGBA').resize((140,188))).astype(int);a=a[...,:3]*a[...,3:]//255
            if p is not None:d.append(abs(a-p).mean())
            else:f0=a
            p=a
        o=Image.open(f'/root/w/aud/g/{s}.webp')
        import os
        d.append(abs(f0-p).mean())
        print(s,n,o.n_frames,'max/med',round(max(d)/np.median(d),1),'en',int(np.argmax(d)),'KB',os.path.getsize(f'{R}/{s}.webp')//1000,os.path.getsize(f'/root/w/aud/g/{s}.webp')//1000)
        ImageDraw.Draw(S).text((5,5),s,fill=(255,200,0));T.append(S)
    G=Image.new('RGB',(2000,1200))
    for j,t in enumerate(T):G.paste(t,(0,j*600))
    G.save(f'rv{k}.jpg',quality=88)
with cf.ProcessPoolExecutor(8) as e:list(e.map(one,range((len(L)+1)//2)))
