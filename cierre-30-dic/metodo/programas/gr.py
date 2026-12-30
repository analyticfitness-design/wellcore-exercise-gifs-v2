"""gr.py salida ruta x0 y0 x1 y1 escala cuadro… : recortes con rejilla de 20 (coordenadas 560)"""
import sys,cv2,numpy as np
from reparar import leer
o,p=sys.argv[1:3];x0,y0,x1,y1=map(int,sys.argv[3:7]);k=float(sys.argv[7]);F,_=leer(p);L=[]
for i in sys.argv[8:]:
    f=F[int(i)].astype(np.float32);s=k*560/f.shape[1];a=f[...,3:]/255;v=(f[...,:3]*a+np.array([255,0,255])*(1-a)).astype(np.uint8)
    e=f.shape[1]/560;v=v[int(y0*e):int(y1*e),int(x0*e):int(x1*e)];v=cv2.resize(v,(int((x1-x0)*k),int((y1-y0)*k)),interpolation=cv2.INTER_CUBIC)
    for x in range(-(-x0//20)*20,x1,20):cv2.line(v,(int((x-x0)*k),0),(int((x-x0)*k),v.shape[0]),(0,200,255),1);cv2.putText(v,str(x),(int((x-x0)*k)+1,9),0,.33,(255,255,0),1)
    for y in range(-(-y0//20)*20,y1,20):cv2.line(v,(0,int((y-y0)*k)),(v.shape[1],int((y-y0)*k)),(0,200,255),1);cv2.putText(v,str(y),(1,int((y-y0)*k)-1),0,.33,(255,255,0),1)
    cv2.putText(v,'#'+i,(30,24),0,.6,(0,255,0),2);L.append(v)
n=max(1,min(len(L),int(1980//L[0].shape[1])));L+= [np.zeros_like(L[0])]*(-len(L)%n)
cv2.imwrite(o,np.vstack([np.hstack(L[i:i+n]) for i in range(0,len(L),n)])[...,::-1])
