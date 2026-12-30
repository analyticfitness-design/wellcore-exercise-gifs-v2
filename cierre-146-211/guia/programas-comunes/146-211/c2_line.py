import numpy as np,cv2
from PIL import Image
def linea(j,t0,ax,ver=False):
    im=Image.open('g/press-de-pecho-trx-mujer.webp');im.seek(j);f=np.array(im.convert('RGBA'));c=f[...,:3].astype(int)
    osc=(c.max(2)<95)&((c.max(2)-c.min(2))<30)&(f[...,3]>150)
    Y=[];X=[];W=[]
    for y in range(2,250):
        x0=t0+(ax-t0)*y/258
        xs=np.nonzero(osc[y,int(x0)-20:int(x0)+20])[0]+int(x0)-20
        if not len(xs):continue
        g=np.split(xs,np.nonzero(np.diff(xs)>1)[0]+1);s=min(g,key=lambda v:abs(v.mean()-x0))
        if 8<=len(s)<=22:Y.append(y);X.append(s.mean());W.append(len(s))
    Y=np.array(Y);X=np.array(X);W=np.array(W)
    p=np.polyfit(Y,X,1)
    for k in range(3):
        r=np.abs(np.polyval(p,Y)-X);m=r<max(np.percentile(r,70),2);p=np.polyfit(Y[m],X[m],1)
    return p,np.median(W),len(Y)
if __name__=='__main__':
    for j,(t0,ax) in {2:(146,142),3:(156,162),4:(166,180),5:(174,191),6:(181,201),7:(184,212),9:(196,227),10:(200,232),11:(204,238),12:(205,242),13:(207,247),14:(208,251)}.items():
        p,w,n=linea(j,t0,ax);print(j,np.round(p,3),w,n,'x@0,60,150,240',np.round(np.polyval(p,[0,60,150,240])))
