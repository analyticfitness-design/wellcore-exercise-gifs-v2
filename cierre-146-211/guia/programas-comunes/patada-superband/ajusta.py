import numpy as np,cv2,sys
from scipy.optimize import minimize
from rig import *
from ver import g
from PIL import Image,ImageDraw
s=sys.argv[1];a=np.load(f'../chk/{s}.npy',mmap_mode='r');c=R[s]['c'];p=pieza(a,s)
BG=np.array([.1,.9,.2])
def fr(f,sg):
    x=np.array(a[f]).astype(np.float32)/255;x=x[...,:3]*x[...,3:]+(1-x[...,3:])*BG;x=cv2.copyMakeBorder(x,200,200,200,200,cv2.BORDER_CONSTANT,value=(-1,-1,-1));return cv2.GaussianBlur(x,(0,0),sg) if sg else x
pc=p[...,:3]+(1-p[...,3:])*BG
al=p[...,3];yy,xx=np.nonzero(al>.6);k=np.random.RandomState(0).permutation(len(xx))[:2500];P=np.stack([xx[k],yy[k]],1).astype(float)
P=P[np.abs(P[:,0]-R[s]['J'][0])<400]
an=(cv2.dilate((al>.3).astype(np.uint8),np.ones((13,13)))>0)&(cv2.dilate((al>.05).astype(np.uint8),np.ones((5,5)))==0);an[:, :R[s]['px']+12]=0
yo,xo=np.nonzero(an);k=np.random.RandomState(1).permutation(len(xo))[:700];O=np.stack([xo[k],yo[k]],1).astype(float)
def cost(v,F,Cp):
    q=poner(doblar(P,s,v[3]),s,*v[:3]);z=cv2.remap(F,(q[:,0]+200).astype(np.float32),(q[:,1]+200).astype(np.float32),1).reshape(-1,3)
    ok=z.min(1)>-.05;e=np.minimum(np.abs(z-Cp).sum(1),.8)
    q=poner(doblar(O,s,v[3]),s,*v[:3]);z=cv2.remap(F,(q[:,0]+200).astype(np.float32),(q[:,1]+200).astype(np.float32),1).reshape(-1,3)
    o2=z.min(1)>-.05;e2=np.minimum(np.abs(z-BG).sum(1),.8)
    return e[ok].mean()+.35*(e2[o2].mean() if o2.sum()>20 else .8)+.3*(1-ok.mean())
V={c:np.array([*R[s]['J'],0.,0.])};v=V[c].copy();dv=np.zeros(4)
for f in range(c-1,-1,-1):
    best=None
    for sg in (4,1.5):
        F=fr(f,sg);Cp=cv2.GaussianBlur(pc,(0,0),sg)[P[:,1].astype(int),P[:,0].astype(int)]
        for ini in ([v+dv,v,v+dv*1.5] if sg==4 else [best]):
            S=np.vstack([ini]+[ini+np.eye(4)[i]*[8,8,8,8][i]*(1 if sg==4 else .3) for i in range(4)])
            r=minimize(cost,ini,args=(F,Cp),method='Nelder-Mead',options=dict(initial_simplex=S,maxiter=160,xatol=.05,fatol=1e-5))
            if best is None or ini is best or r.fun<bf: best,bf=r.x,r.fun
    dv=.6*(best-v)+.4*dv;v=best;V[f]=v;print(f,np.round(v,1),round(bf,3),flush=True)
W=np.stack([V[i] for i in range(c+1)]);np.save(s+'V.npy',W)
B=np.stack([xx,yy],1)[(cv2.erode((al>.5).astype(np.uint8),np.ones((3,3)))==0)[yy,xx]].astype(float)
S=Image.new('RGB',(4*600,2*840))
for k,f in enumerate(np.linspace(0,c,8).astype(int)):
    im=g(a[f],(260,120,560,540));d=ImageDraw.Draw(im)
    for x,y in poner(doblar(B,s,W[f][3]),s,*W[f][:3]): d.point(((x-260)*2,(y-120)*2),fill=(0,230,0));d.point(((x-260)*2+1,(y-120)*2),fill=(0,230,0))
    S.paste(im,((k%4)*600,k//4*840))
S.resize((1600,1120)).save(s+'a.jpg')
