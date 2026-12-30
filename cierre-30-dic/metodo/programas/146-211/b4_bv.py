import pickle,numpy as np,sys,cv2
sys.argv=['x','h']
from a1_base import *
from PIL import Image,ImageDraw
c,P,B,SU=pickle.load(open('/tmp/b4_banda.pkl','rb'));ix=c['ix']
def pieza(q,k):
    H,W=P[0].shape[:2];Y,X=np.mgrid[:H,:W]
    ek,rk=('ed','rad') if k==4 else ('ei','rai')
    e=np.array(llave(c[ek],ix[q]));h=B[q][k];r=np.array(llave(c[rk],ix[q]))+1
    u=(h-e)/np.hypot(*(h-e));Q=P[q];m=tubo(H,W,[e,h-u*14,h],[r[0]+1.5,r[1]+1,15.5],.8);m=np.maximum(m,tubo(H,W,[h+u*3],14.5,.8))
    pi=np.clip((Q[...,0]-Q[...,2]-20)/14,0,1)*(Q[...,3]/255);pi=cv2.morphologyEx(pi.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5)));return Q*(m*pi)[...,None],e,h
G=Image.new('RGB',(9*260,2*260),(120,190,120))
for q in range(len(P)):
    for row,k in enumerate((2,4)):
        L,e,h=pieza(q,k)
        # girado a horizontal
        a=np.degrees(np.arctan2(*(h-e)[::-1]));M=cv2.getRotationMatrix2D((float(e[0]),float(e[1])),a,1.0);M[:,2]+=np.array([40,130])-e
        z=cv2.warpAffine(L.astype(np.float32),M.astype(np.float32),(260,260),flags=cv2.INTER_CUBIC).clip(0,255)
        t=Image.new('RGBA',(260,260),(120,190,120,255));t.alpha_composite(Image.fromarray(des(z)));ImageDraw.Draw(t).text((3,3),f'q{q} ix{ix[q]} k{k}',fill=(0,0,0));G.paste(t.convert('RGB'),(q*260,row*260))
G.save('v/b4_bpz.png')
