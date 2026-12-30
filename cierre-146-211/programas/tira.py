"""tira.py salida filas_por_columna slug… : una fila por ejercicio con 5 momentos, para escoger de dónde sale una pareja."""
import sys,numpy as np,cv2,concurrent.futures as cf
from PIL import Image
def uno(s):
    im=Image.open(f'/root/w/aud/g/{s}.webp');n=im.n_frames;R=[]
    for i in [0,n//6,n//3,n//2,3*n//4]:
        im.seek(i);f=im.convert('RGBA');f.thumbnail((190,190));b=Image.new('RGBA',(190,190),(215,215,215,255));b.alpha_composite(f,((190-f.width)//2,0));R.append(np.array(b)[...,:3])
    r=np.hstack(R).copy();cv2.putText(r,f'{s} {n}f {im.size[0]}',(3,186),0,.42,(200,0,0),1);return r
if __name__=='__main__':
    c=int(sys.argv[2])
    with cf.ProcessPoolExecutor(4) as e:L=list(e.map(uno,sys.argv[3:]))
    while len(L)%c:L.append(L[0]*0)
    Image.fromarray(np.vstack([np.hstack(L[i:i+c]) for i in range(0,len(L),c)])).save(sys.argv[1],quality=88)
