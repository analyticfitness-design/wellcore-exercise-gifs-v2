import numpy as np,sys,cv2
from PIL import Image
sys.argv=['x']
exec(open('a2_patada.py').read().split("if __name__=='__main__':")[0])
P=plano();T=tabla();C=rap(cv2.GaussianBlur(sobre(P,T),(0,0),.25),Z[:2]);C=retoca(pre(mayor(des(C))))
np.save('/tmp/b4_C.npy',C)
def key(i):
    if i==10:
        BR[10]=[(372,191),(372,150),(400,160),(425,166),(441,176),(449,187),(448,200),(441,214),(434,226),(420,247),(405,265),(394,280),(389,295),(390,312),(384,321),(376,331),(364,331),(352,330),(350,322),(354,315),(352,300),(362,291),(374,276),(382,262),(396,241),(406,220),(410,208),(400,197)];E[10]=tuple(CODO)
    g=DIR-ang(S[i],E[i]) if i<10 else 0
    p=cu(i)*np.clip((recta(BR[i],.8)-.45)*2,0,1)[...,None];M=rot(E[i],g,CODO)
    u=np.array(E[i],float)-S[i];n=np.linalg.norm(u);t=((X-S[i][0])*u[0]+(Y-S[i][1])*u[1])/n;w=np.clip((t-(n-90))/26,0,1);w=w*w*(3-2*w);p=p*w[...,None]
    L,R=DB;G=np.vstack([rot(MANO[0],GDB[i],MANO[i]),[0,0,1]]);M=(Z@np.vstack([M,[0,0,1]]))[:2].astype(np.float32);Q=(np.vstack([M,[0,0,1]])@G)[:2].astype(np.float32)
    b=rap(p,M)
    if i==10:
        r=((b[...,0]>b[...,1]*2.6+25)).astype(np.uint8);b=b*(1-cv2.GaussianBlur(cv2.dilate(r,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6))[...,None]
    return b.astype(np.float32),rap(L,Q).astype(np.float32),rap(R,Q).astype(np.float32)
K={}
for i in [10,9,8,7,6,5,4,0]:
    b,l,r=key(i);K[i]=(b,l,r)
    np.save(f'/tmp/b4_k{i}.npy',np.stack([b,l,r]))
S_=Image.new('RGB',(4*300,2*330),(150,200,150))
for j,i in enumerate([10,9,8,7,6,5,4,0]):
    b,l,r=K[i];z=sobre(sobre(l,sobre(b,r)),C);a=des(z)
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(a));S_.paste(q.crop((230,150,530,480)).convert('RGB'),(j%4*300,j//4*330))
S_.resize((2400,1320),3).save('v/b4_pmk.png')
S_=Image.new('RGB',(4*300,2*330),(150,200,150))
for j,i in enumerate([10,9,8,7,6,5,4,0]):
    b,l,r=K[i];a=des(b)
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(a));S_.paste(q.crop((230,150,530,480)).convert('RGB'),(j%4*300,j//4*330))
S_.resize((2400,1320),3).save('v/b4_pmk2.png')
a=des(C);q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(a));q.crop((100,150,530,520)).resize((1290,1110),3).save('v/b4_pmC.png')
