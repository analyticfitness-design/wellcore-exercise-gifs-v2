"""c2: manos entrelazadas sobre el agarre en D (pallof mujer). python3 c2_pm_h.py dx dy"""
import sys,numpy as np,cv2
from PIL import Image
import b2_175h as H
from b2_175h import pre,sobre,des,poly
from orilla import orilla
W0=np.array(Image.open('v/b2_w0.png'));W1=np.array(Image.open('v/b2_w1.png'))
def limpio(a,er=True):
    """alfa sin halo: corta lo tenue y afina el borde."""
    al=a[...,3]/255.;n=np.clip((al-.35)/.55,0,1);n=cv2.GaussianBlur(n.astype(np.float32),(0,0),.55)
    k=np.where(al>1e-3,n/np.maximum(al,1e-3),0);return a*np.minimum(k,1/np.maximum(al,1e-3))[...,None]
def mover(a,dx,dy,s=1.0,c=(380,178)):
    M=cv2.getRotationMatrix2D(c,0,s);M[0,2]+=dx;M[1,2]+=dy;return cv2.warpAffine(a,M,(560,752),flags=cv2.INTER_LINEAR)
def manos(dx=-19,dy=2):
    w1=orilla(W1.copy())
    cerca=limpio(pre(w1,poly([(343,170),(354,157),(369,153),(380,161),(383,167),(384,178),(383,193),(373,197),(357,197),(347,187),(341,182)],.6)))
    lejos=limpio(pre(w1,poly([(389,166),(394,159),(403,153),(409,155),(411,163),(418,170),(418,188),(406,199),(393,197),(387,188),(387,174)],.6)))
    p=H.texturas()[2];al=np.maximum(p[...,3:],1);rgb=p[...,:3]*255/al
    neg=((rgb.max(2)<70)|((rgb.max(2)-rgb.min(2)<22)&(rgb.max(2)<200))).astype(np.float32)
    neg=cv2.GaussianBlur(cv2.morphologyEx(neg,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),(0,0),.5)
    D=p*neg[...,None]
    M=cv2.getRotationMatrix2D((342,229),0,.82);M[0,2]+=382-342-4;M[1,2]+=177-229
    D=cv2.warpAffine(D,M,(560,752),flags=cv2.INTER_LINEAR)
    l2=mover(lejos,dx,dy)
    # sombra de la mano de encima
    sh=cv2.GaussianBlur(mover(l2[...,3],-3,1),(0,0),2)/255.
    base=sobre(D,cerca);base[...,:3]*=(1-.35*sh*(1-l2[...,3]/255.))[...,None]
    return sobre(l2,base)
if __name__=='__main__':
    r=[]
    for dx in (-13,-18,-23):
        h=manos(dx,2);r.append(Image.fromarray(des(h)).crop((320,140,440,230)).resize((720,540),3))
    G=Image.new('RGB',(2170,540),(255,0,255))
    for i,x in enumerate(r):q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(i*724,0))
    G.save('v/c2_manos.jpg',quality=92)
