# limpia la mancha oscura de la muñeca lejana en las claves 5..8 y muestra antes/despues
import pickle,sys,numpy as np,cv2
sys.argv=['x','h']
from a1_base import *
from PIL import Image,ImageDraw
c,P,B,SU=pickle.load(open('/tmp/b4_banda.pkl','rb'));ix=c['ix'];H,W=752,560
P=[p.astype(np.float32) for p in P]
def limpia(q):
    e=np.array(llave(c['ed'],ix[q]));h=B[q][4];u=(h-e)/np.hypot(*(h-e));f=des(P[q]);s=f[...,:3].astype(np.float32)
    zona=(tubo(H,W,[h-u*46,h-u*6],14)>.5)&(f[...,3]>60)
    L=s@np.float32([.3,.59,.11]);dentro=cv2.erode((f[...,3]>200).astype(np.uint8),np.ones((5,5)))>0
    piel=zona&dentro&(s[...,0]-s[...,2]>40)&(L>85);col=np.median(s[piel],0);Lm=float(np.median(L[piel]))
    md=zona&dentro&((L<Lm*.72)|(s[...,0]-s[...,2]<28));md=cv2.morphologyEx(md.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3)));md=cv2.dilate(md,np.ones((5,5)))>0
    md&=dentro
    r=tapa(f,md|~(f[...,3]>200)&zona,6)[...,:3].astype(np.float32);r=cv2.GaussianBlur(r,(0,0),1.2)
    Lr=r@np.float32([.3,.59,.11]);r=r*(np.clip(Lr,Lm*.78,Lm*1.1)/np.maximum(Lr,1))[...,None]
    r=r*.5+col*(np.clip(Lr,Lm*.78,Lm*1.1)/Lm)[...,None]*.5
    w=cv2.GaussianBlur(md.astype(np.float32),(0,0),1.1)[...,None]*(f[...,3:]>200)
    det=(L-cv2.GaussianBlur(L,(0,0),2.5))*.35
    f[...,:3]=np.clip(s*(1-w)+(r+det[...,None]*0)*w,0,255).round();return pre(f).astype(np.float32),int(md.sum())
NP=list(P)
for q in (5,6,7,8):NP[q],n=limpia(q);print(q,n)
if __name__=='__main__':
    G=Image.new('RGB',(4*400,800),(150,200,150))
    for j,q in enumerate((5,6,7,8)):
        for row,p in enumerate((P[q],NP[q])):
            t=Image.new('RGBA',(560,752),(150,200,150,255));t.alpha_composite(Image.fromarray(des(p)));h=B[q][4];G.paste(t.crop((int(h[0])-60,int(h[1])-40,int(h[0])+30,int(h[1])+50)).resize((400,400),3).convert('RGB'),(j*400,row*400))
    G.save('v/b4_bm.png')
    pickle.dump((c,NP,B,SU),open('/tmp/b4_banda2.pkl','wb'))
