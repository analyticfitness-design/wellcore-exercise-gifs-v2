"""Dibuja mallas con textura (muestreo bicúbico, alfa premultiplicado). Sin tarjeta gráfica."""
import numpy as np, numba as nb
@nb.njit(fastmath=True)
def _w(t):
    a=-.5
    return (((a*t-2*a)*t+a)*t, ((a+2)*t-(a+3))*t*t+1, ((-(a+2)*t+(2*a+3))*t-a)*t, (a-a*t)*t*t)
@nb.njit(fastmath=True)
def _tri(dst,tex,P,Q,T,op):
    H,W=dst.shape[:2];h,w=tex.shape[:2]
    for k in range(T.shape[0]):
        a,b,c=T[k];x0,y0=P[a];x1,y1=P[b];x2,y2=P[c]
        d=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(d)<1e-9: continue
        for y in range(max(0,int(np.floor(min(y0,y1,y2)))),min(H,int(np.ceil(max(y0,y1,y2)))+1)):
            for x in range(max(0,int(np.floor(min(x0,x1,x2)))),min(W,int(np.ceil(max(x0,x1,x2)))+1)):
                px,py=x+.5,y+.5
                l1=((px-x0)*(y2-y0)-(x2-x0)*(py-y0))/d; l2=((x1-x0)*(py-y0)-(px-x0)*(y1-y0))/d; l0=1-l1-l2
                # regla de borde: cada píxel es de un solo triángulo
                if l0<0 or l1<0 or l2<0: continue
                if (l0==0 or l1==0 or l2==0) and (k&1): continue
                u=l0*Q[a,0]+l1*Q[b,0]+l2*Q[c,0]-.5; v=l0*Q[a,1]+l1*Q[b,1]+l2*Q[c,1]-.5
                iu,iv=int(np.floor(u)),int(np.floor(v))
                if iu<-1 or iv<-1 or iu>w or iv>h: continue
                wu=_w(1-(u-iu)-0+0) if False else _w(u-iu); wv=_w(v-iv)
                r=g=bl=al=0.
                for j in range(4):
                    yy=min(max(iv+j-1,0),h-1)
                    for i in range(4):
                        xx=min(max(iu+i-1,0),w-1);q=wu[i]*wv[j]
                        r+=q*tex[yy,xx,0];g+=q*tex[yy,xx,1];bl+=q*tex[yy,xx,2];al+=q*tex[yy,xx,3]
                al=min(max(al,0.),1.);r=min(max(r,0.),al)*op;g=min(max(g,0.),al)*op;bl=min(max(bl,0.),al)*op;al*=op
                m=1-al;dst[y,x,0]=r+m*dst[y,x,0];dst[y,x,1]=g+m*dst[y,x,1];dst[y,x,2]=bl+m*dst[y,x,2];dst[y,x,3]=al+m*dst[y,x,3]
def rejilla(w,h,n=90):
    nx=max(1,int(np.ceil(w/(max(w,h)/n))));ny=max(1,int(np.ceil(h/(max(w,h)/n))))
    X,Y=np.meshgrid(np.linspace(0,w,nx+1),np.linspace(0,h,ny+1));Q=np.stack([X.ravel(),Y.ravel()],1)
    i=(np.arange(ny)[:,None]*(nx+1)+np.arange(nx)).ravel();T=np.concatenate([np.stack([i,i+1,i+nx+1],1),np.stack([i+1,i+nx+2,i+nx+1],1)])
    return Q,T
def dibujar(dst,tex,P,Q,T,op=1.): _tri(dst,tex,P.astype(np.float64),Q.astype(np.float64),T.astype(np.int64),float(op))
def premult(im):
    f=im.astype(np.float32)/255.; f[...,:3]*=f[...,3:]; return f
