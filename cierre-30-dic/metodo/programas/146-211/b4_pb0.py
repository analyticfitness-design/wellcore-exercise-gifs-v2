import sys,numpy as np,cv2
sys.argv=['x']
from PIL import Image,ImageDraw
import a2_cerrado as C
from a2_cerrado import *
def capas(f):
    ph=np.radians(7+(F1-7)*f);el=lambda S,k:S+k*np.array([62*np.sin(ph),-74*np.cos(ph)])
    EN,EF=el(SN,1.),el(SF,.86);th=np.radians(-3+3*f);gn=EN+(92-6*f)*np.array([np.sin(th),-np.cos(th)]);V=np.array([127,-26-(gn[1]-256)*.15]);gf=gn+V*.315
    b1=pon(pz(PBF),PBF[1],PBF[2],SF,EF,1.);a1=pon(pz(PAF),PAF[1],PAF[2],EF,gf,.95);b2=pon(pz(PB),PB[1],PB[2],SN,EN,1.);a2=pon(pz(PA),PA[1],PA[2],EN,gn,1.)
    return dict(EN=EN,EF=EF,gn=gn,gf=gf,b1=b1,a1=a1,b2=b2,a2=a2)
A=np.float32([[1,0,-42],[0,1,-20]])
L=capas(0.)
for k in ('EN','EF','gn','gf'):print(k,np.round(L[k]-(42,20),1))
S=Image.new('RGB',(4*360,720),(150,200,150))
for j,k in enumerate(('a2','b2','a1','b1')):
    q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(des(cv2.warpAffine(L[k].astype(np.float32),A,(W,H)).clip(0,255))));c=q.crop((190,230,310,470)).resize((360,720),3)
    d=ImageDraw.Draw(c)
    for v in range(190,310,10):d.line([((v-190)*3,0),((v-190)*3,720)],fill=(0,0,255) if v%50 else (255,0,0));d.text(((v-190)*3+1,1),str(v),fill=(0,0,0))
    for v in range(230,470,10):d.line([(0,(v-230)*3),(360,(v-230)*3)],fill=(0,0,255) if v%50 else (255,0,0));d.text((1,(v-230)*3+1),str(v),fill=(0,0,0))
    d.text((150,700),k,fill=(0,0,0));S.paste(c.convert('RGB'),(j*360,0))
S.save('v/b4_pb0.png')
