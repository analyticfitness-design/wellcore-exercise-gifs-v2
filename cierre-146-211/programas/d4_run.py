"""python3 d4_run.py modulo a b   (renderiza cuadros a..b-1 a /tmp/d4_<mod>_NNN.npy)
   python3 d4_run.py modulo enc salida.webp"""
import sys,importlib,numpy as np
from multiprocessing import Pool
M=importlib.import_module(sys.argv[1])
def uno(i):np.save(f'/tmp/{sys.argv[1]}_{i:03d}.npy',M.cuadro(i));return i
if __name__=='__main__':
    if sys.argv[2]=='enc':
        from d4_rig import guardar
        F=[np.load(f'/tmp/{sys.argv[1]}_{i:03d}.npy') for i in range(M.N)]
        guardar(F,sys.argv[3],90);print('listo',sys.argv[3])
    else:
        a,b=int(sys.argv[2]),min(int(sys.argv[3]),M.N)
        with Pool(3) as p:p.map(uno,range(a,b))
        print('ok',a,b)
