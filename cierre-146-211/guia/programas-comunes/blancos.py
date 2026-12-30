# quita restos de fondo blanco encerrados en la figura: python3 blancos.py entrada salida y0 [min]
import sys,numpy as np,cv2
from PIL import Image,ImageSequence
e,s,y0=sys.argv[1],sys.argv[2],int(sys.argv[3]);mn=int(sys.argv[4]) if len(sys.argv)>4 else 205
im=Image.open(e);F=[];D=[]
for i,f in enumerate(ImageSequence.Iterator(im)):
    D.append(f.info.get('duration',83));a=np.array(f.convert('RGBA'));r=a[...,:3].astype(int)
    m=((r.min(2)>mn)&(r.max(2)-r.min(2)<(60 if len(sys.argv)>5 else 22))&(a[...,3]>40)).astype(np.uint8);m[:y0]=0
    if len(sys.argv)>5:
        x0,x1,y1=map(int,sys.argv[5].split(","));m[:,:x0]=0;m[:,x1:]=0;m[y1:]=0
    n,l,st,_=cv2.connectedComponentsWithStats(m,8);q=np.zeros_like(m)
    for k in range(1,n):
        if st[k,4]>=5:q[l==k]=1;print(i,st[k].tolist(),end='; ')
    if q.any():
        d=cv2.dilate(q,np.ones((5,5)))>0;cl=(r.min(2)>140)&(r.max(2)-r.min(2)<40)
        z=(q>0)|(d&cl);al=a[...,3].astype(float);al[z]=0
        b=cv2.GaussianBlur(al,(0,0),.7);bo=cv2.dilate(z.astype(np.uint8),np.ones((3,3)))>0
        al[bo]=np.minimum(al,b)[bo];a[...,3]=al.astype(np.uint8)
    F.append(Image.fromarray(a))
F[0].save(s,save_all=True,append_images=F[1:],duration=D,loop=0,quality=90,method=4,disposal=2);print('\n',len(F),D[:3])
