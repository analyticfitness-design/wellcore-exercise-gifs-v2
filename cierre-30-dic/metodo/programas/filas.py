"""filas.py salida slug… : una fila de 7 momentos por animación, dos por renglón"""
import sys,cv2,numpy as np
from PIL import Image
import concurrent.futures as cf
def f(s):
    im=Image.open(f'/root/w/aud/g/{s}.webp');n=im.n_frames;R=[]
    for i in range(7):
        im.seek(i*n//7);x=im.convert('RGBA').resize((140,188));q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);R.append(np.asarray(q.convert('RGB')))
    r=np.hstack(R)[...,::-1].copy();cv2.putText(r,f'{s} {n}',(3,184),0,.42,(255,255,255),1);return r
L=list(cf.ThreadPoolExecutor(4).map(f,sys.argv[2:]));L+=[L[0]*0]*(len(L)%2)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(L[i:i+2]) for i in range(0,len(L),2)]))
