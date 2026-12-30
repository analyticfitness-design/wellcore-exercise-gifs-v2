# 159 patada de triceps mujer: brazo y antebrazo rigidos, una sola mancuerna solida (sin cuadros inventados)
import numpy as np,sys,cv2
_a=sys.argv[1:];sys.argv=['x']
exec(open('a2_patada.py').read().split("if __name__=='__main__':")[0])
exec('def arregla'+open('a2_pat2.py').read().split('def arregla')[1].split("if __name__")[0])
C=arregla(np.load('/tmp/b4_C.npy').astype(np.float32)).astype(np.float32);b,l,r=np.load('/tmp/b4_k6.npy').astype(np.float32)
Ec=np.float32([360.2,254.3]);TH=78.8
u=np.array([276,230])-Ec;u/=np.linalg.norm(u);v=np.array([382,366])-Ec;v/=np.linalg.norm(v);n=v-u
d=((X-Ec[0])*n[0]+(Y-Ec[1])*n[1])/np.linalg.norm(n);w=np.clip(d/3+.5,0,1);dist=np.hypot(X-Ec[0],Y-Ec[1]);disco=np.clip((17-dist)/6,0,1)
b0=np.load('/tmp/b4_k0.npy').astype(np.float32)[0];v0=np.array([471,298])-Ec;v0/=np.linalg.norm(v0);n0=v0-u
w0=np.clip(((X-Ec[0])*n0[0]+(Y-Ec[1])*n0[1])/np.linalg.norm(n0)/6+.5,0,1);UP=b0*np.maximum(1-w0,disco*.9)[...,None];FO=b*np.maximum(w,disco)[...,None]
def arma(th):
    M=rot(Ec,th-TH,Ec)
    z=sobre(rap(r,M),sobre(UP,C));z=sobre(rap(FO,M),z);return sobre(rap(l,M),z)
r_=recorrido(96,.42,.08,.46)
def cuadro(j):
    g=arma(118-96*r_[j]);return des(luz(g,0,.4+.6*r_[j]+.02*np.sin(j*1.3)))
if __name__=='__main__':
    if _a and _a[0]=='foto':
        from PIL import Image
        S=Image.new('RGB',(4*330,330),(150,200,150))
        for k,th in enumerate([118,90,55,22]):
            q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(des(arma(th))));S.paste(q.crop((200,150,530,480)).convert('RGB'),(k*330,0))
        S.resize((2400,600),3).save('v/b4_pmr.png');sys.exit()
    F=np.stack([cuadro(j) for j in range(96)])
    guardar(F,[42,42,41]*32,'rG/patada-de-triceps-con-mancuerna-mujer.webp',90)
