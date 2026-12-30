"""c2: utilidades de brazo en dos huesos (textura de un brazo estirado, sin intermedios)."""
import numpy as np,cv2
from b2_175h import pre,sobre,des,poly,seg
yy,xx=np.mgrid[:752,:560].astype(np.float32)
def capsula(p0,p1,r0,r1):
    p0=np.float32(p0);d=np.float32(p1)-p0
    t=np.clip(((xx-p0[0])*d[0]+(yy-p0[1])*d[1])/(d@d),0,1)
    q=np.hypot(xx-p0[0]-t*d[0],yy-p0[1]-t*d[1]);return np.clip(r0+(r1-r0)*t-q+.5,0,1)
def mayor(z,um=40):
    k,l,s,_=cv2.connectedComponentsWithStats((z[...,3]>um).astype(np.uint8),8)
    big=1+np.argmax(s[1:,4]);z[~(cv2.dilate((l==big).astype(np.uint8),np.ones((3,3),np.uint8))>0)]=0;return z
def colores(a):
    al=a[...,3];rgb=(a[...,:3]*255/np.maximum(al,1)[...,None]).clip(0,255).astype(np.uint8)
    return cv2.inpaint(rgb,(al<200).astype(np.uint8),4,cv2.INPAINT_NS).astype(np.float32)
def sdf(a):
    al=a[...,3]/255.;m=(al>.5).astype(np.uint8)
    d=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    return np.where(np.abs(d)<=1.5,al-.5,d-.5*np.sign(d))
def hueso(tex,G0,G1,S,E,w,an=1.0):
    """w=0: ancho an; w=1: ancho -an. Forma y color se funden sin doble borde."""
    if w<=.001:return seg(tex,G0,G1,S,E,an)
    if w>=.999:return seg(tex,G0,G1,S,E,-an)
    a=seg(tex,G0,G1,S,E,an);b=seg(tex,G0,G1,S,E,-an)
    d=sdf(a)*(1-w)+sdf(b)*w;al=cv2.GaussianBlur(np.clip(d+.5,0,1).astype(np.float32),(0,0),.5)
    c=colores(a)*(1-w)+colores(b)*w
    return np.dstack([c*al[...,None],al*255]).astype(np.float32)
def L(a,b,u):return np.float32(a)*(1-u)+np.float32(b)*u
def polar(S,ang,l):a=np.deg2rad(ang);return np.float32(S)+np.float32((np.cos(a),np.sin(a)))*l
def cable(p,a):
    Lc=np.zeros((752*3,560*3,4),np.uint8);p3=(int(p[0]*3),int(p[1]*3));a3=(int(a[0]*3),int(a[1]*3))
    cv2.line(Lc,p3,a3,(22,22,24,255),8,cv2.LINE_AA);cv2.line(Lc,(p3[0],p3[1]-2),(a3[0],a3[1]-2),(78,80,84,255),2,cv2.LINE_AA)
    return cv2.resize(Lc,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32)
def sombra(o,capa,dx,dy,s,k):
    sh=cv2.GaussianBlur(cv2.warpAffine(capa[...,3],np.float32([[1,0,dx],[0,1,dy]]),(560,752)),(0,0),s)/255.
    o[...,:3]*=(1-k*sh)[...,None];return o
def paso(t):return .45*t+.55*(.5-.5*np.cos(np.pi*t))
def recorrido(x,T=((0,0),(.07,0),(.40,1),(.62,1),(.95,0),(1,0))):
    for (a,p),(b,q) in zip(T,T[1:]):
        if a<=x<=b:return p+(q-p)*paso((x-a)/(b-a))
    return T[-1][1]
