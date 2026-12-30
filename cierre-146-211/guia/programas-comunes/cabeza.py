"""Pone una cabeza nueva sobre el cuerpo ya aprobado, sin mover el cuerpo: python3 cabeza.py cuerpo.png cabeza.png salida.png
La imagen nueva debe traer el mismo cuerpo en la misma postura. Se alinea por el torso, se ajusta el ancho del cuello y se funde en el cuello."""
import sys,cv2,numpy as np
CORTE=(222,262)   # filas donde la cabeza nueva pasa al cuerpo de siempre
TORSO=(slice(270,640),slice(330,640))
def lee(f): return cv2.imread(f,-1).astype(np.float32)
def prem(a): a=a/255; a[...,:3]*=a[...,3:]; return a
def montar(fc,fh):
    c,h=prem(lee(fc)),prem(lee(fh)); H,W=c.shape[:2]
    g=lambda x:cv2.cvtColor(x[...,:3],cv2.COLOR_BGR2GRAY)[TORSO]
    M=np.eye(2,3,dtype=np.float32); r,M=cv2.findTransformECC(g(c),g(h),M,cv2.MOTION_AFFINE,(3,300,1e-7),None,5)
    print('parecido del torso',round(r,4),M.round(4).tolist())
    M[0,0]=M[1,1]=(M[0,0]+M[1,1])/2; M[0,1]=M[1,0]=0; y0,x0=450,480   # solo escala pareja y traslado
    o=np.array([x0,y0]); A=cv2.transform(np.float32([[[x0,y0]]]),np.float32(M))[0,0]
    h=cv2.warpAffine(h,np.float32(M),(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).clip(0,1)
    # ancho del cuello: cada fila se estira hasta el borde del cuerpo, y se suelta hacia la quijada
    e=lambda x,y:np.where(x[y,:,3]>.5)[0][[0,-1]]; mx,my=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    ys=np.arange(CORTE[0]-6,CORTE[1]+4); d=np.array([np.r_[e(c,y),e(h,y)] for y in ys],float); print('cuello, falta por lado (px)',(d[:,:2]-d[:,2:]).mean(0).round(1))
    for j in range(4): d[:,j]=np.convolve(np.pad(d[:,j],4,'edge'),np.ones(9)/9,'valid')
    for y in range(CORTE[0]-70,CORTE[1]+4):
        k=max(0,y-ys[0]); w=np.clip((y-(CORTE[0]-70))/64,0,1); w=w*w*(3-2*w); a0,a1,b0,b1=d[k]; a0=b0+(a0-b0)*w; a1=b1+(a1-b1)*w
        mx[y]=np.interp(np.arange(W),[0,a0-60,a0,a1,a1+60,W],[0,a0-60,b0,b1,a1+60,W])
    h=cv2.remap(h,mx,my,cv2.INTER_CUBIC).clip(0,1)
    # tono de la piel del cuello
    z=(slice(CORTE[0],CORTE[1]+10),slice(470,540)); f=c[z][...,:3].mean((0,1))/h[z][...,:3].mean((0,1)); print('tono',f.round(3))
    t=np.clip((np.arange(H)-CORTE[0]+60)/60,0,1)[:,None,None]; h[...,:3]*=1+(f-1)*t
    m=np.clip((np.arange(H)-CORTE[0])/(CORTE[1]-CORTE[0]),0,1); m=(m*m*(3-2*m))[:,None,None]
    s=(h*(1-m)+c*m).clip(0,1); a=s[...,3:]; s[...,:3]=np.where(a>1e-3,s[...,:3]/np.maximum(a,1e-3),0); return (s*255+.5).clip(0,255).astype(np.uint8)
if __name__=='__main__': cv2.imwrite(sys.argv[3],montar(sys.argv[1],sys.argv[2]))
