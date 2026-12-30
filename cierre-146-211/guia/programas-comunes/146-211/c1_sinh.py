# cuadros del hombre SIN banda, para revisar el cuerpo. python3 c1_sinh.py
import sys,numpy as np,cv2,os,pickle
sys.argv=['x','h']
import a1_banda as A1
from a1_base import *
A1.banda=lambda q,p,b,c,fa=0.:p
import b4_banda as B4
def uno(i):
    B4.c['_m']={}
    x=B4.PS[i];p,y=B4.S(x);b=llave({k:B4.B[k] for k in range(len(B4.B))},y)
    if 4.02<y<4.98:p=B4.brazos(p,y);b=A1.mueve(b,B4.c)
    else:p=A1.punos(p,B4.P,B4.B,y,B4.c)
    p=A1.rojo('h',p,b,B4.c,x);return p,b,y
if __name__=='__main__':
    os.makedirs('/tmp/c1_h',exist_ok=True)
    import time;t=time.time()
    for i in range(108):
        if os.path.exists(f'/tmp/c1_h/{i}.pkl'):continue
        p,b,y=uno(i);pickle.dump((p.astype(np.float32),b,y),open(f'/tmp/c1_h/{i}.pkl','wb'))
        if time.time()-t>50:break
    print(len(os.listdir('/tmp/c1_h')))
