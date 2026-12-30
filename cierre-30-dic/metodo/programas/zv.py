"""zv.py salida x0 y0 x1 y1 escala cuadro… : amplía los cuadros armados de la última prueba (ver.npy), coordenadas finales, con rejilla de 20"""
import sys,cv2,numpy as np
k_=sys.argv.pop(1);L=np.load(f'ver-{k_}.npy');x0,y0,x1,y1=map(int,sys.argv[2:6]);k=float(sys.argv[6]);o=[]
for i in map(int,sys.argv[7:]):
    z=L[i];v=(z[...,:3]+np.array([255,0,255])*(1-z[...,3:]/255)).clip(0,255).astype(np.uint8)[y0:y1,x0:x1];v=cv2.resize(v,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
    for x in range(-(-x0//20)*20,x1,20):cv2.putText(v,str(x),(int((x-x0)*k),9),0,.35,(255,255,0),1);cv2.line(v,(int((x-x0)*k),0),(int((x-x0)*k),4),(255,255,0),1)
    for y in range(-(-y0//20)*20,y1,20):cv2.putText(v,str(y),(1,int((y-y0)*k)+4),0,.35,(255,255,0),1)
    cv2.putText(v,'#%d'%i,(30,24),0,.6,(0,255,0),2);o.append(v)
n=max(1,min(len(o),1980//o[0].shape[1]));o+=[o[0]*0]*(-len(o)%n);cv2.imwrite(sys.argv[1],np.vstack([np.hstack(o[i:i+n]) for i in range(0,len(o),n)])[...,::-1])
