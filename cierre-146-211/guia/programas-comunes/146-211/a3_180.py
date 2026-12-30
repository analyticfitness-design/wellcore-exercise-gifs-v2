"""180 crunch oblicuo en TRX: como el 183 pero la rodilla de cerca sale por fuera y llega al codo; muslo y pierna en dos piezas con giro en la rodilla. python3 a3_180.py h|m [f]"""
import sys,numpy as np,cv2;from a3_susp import *;from scipy.interpolate import PchipInterpolator as PI
def dos(leg,c,r,T):
    """muslo y pierna, cada una con el disco de la rodilla"""
    H,W=leg.shape[:2];Y,X=np.mgrid[:H,:W];M=lambda z:np.array([z[0]*T[0]+T[1],z[1]*T[0]+T[2]]);h,k,a=M(c['cad']),M(c['kc']),M(c['an']);r*=T[0]
    u=(k-h)/np.linalg.norm(k-h);v=(a-k)/np.linalg.norm(a-k);b=u-v;b/=np.linalg.norm(b) # bisectriz: >0 no distingue; se corta con la perpendicular
    s=(X-k[0])*(u+v)[0]+(Y-k[1])*(u+v)[1];s/=np.linalg.norm(u+v);d=np.hypot(X-k[0],Y-k[1]);di=np.clip(r-d+.5,0,1)
    return leg*np.maximum(np.clip(.5-s,0,1),di)[...,None],leg*np.maximum(np.clip(.5+s,0,1),di)[...,None],k
def hacer(q,foto,nom,T,clave,A,sep,r,kc,n=108,delante=True,lej=None):
    c=dict(FIG[q]);c['kc']=kc;cu,leg=parte(c);cu,leg=lienzo(cu,*T),lienzo(leg,*T);H,W=752,560;k=T[0];M=lambda L:[(x*k+T[1],y*k+T[2]) for x,y in L];cad,hom,K0,a0,t0=[np.array(M([c[z]])[0]) for z in('cad','hom','kc','an','toe')]
    mu,pi,_=dos(leg,c,r,T);osc=np.array([.74,.74,.74,1.],np.float32);A=np.array(A,float);m=pol(H,W,[M(c['mz'])],6*k)*(cu[...,3]/255)
    if q=='h':m=m*cv2.GaussianBlur(cv2.erode((cu[...,:3].max(2)<88).astype(np.float32),np.ones((3,3))),(0,0),1.2)
    fb=fibras((H,W),20);pc=PI([z[0] for z in clave],np.array([z[1] for z in clave],float));o=[];LC=None
    def tob(g,dy):
        d=(g[:2]+(0,dy))*k;return gira([a0],K0,g[3],*(gira([K0],cad,g[2],*d)[0]-K0))[0]
    LC=np.linalg.norm(tob(pc(0.),0)-A)
    for i in ([0,12,20,28,54] if foto else range(n)):
        x=min(max(ciclo(i,n,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/n);g=pc(x);g[1]+=brentq(lambda d:np.linalg.norm(tob(g,d)-A)-LC,-190,190);dh=g[:2]*k;gt,gs,gp=g[2:5]
        tr=M(c['tor']);wt=[np.clip((z[0]-hom[0])/(cad[0]-hom[0]),0,1) for z in tr];fi=M(c['fijo']);Qt=[np.array(z)*(1-u)+gira([z],cad,gp,*dh)[0]*u for z,u in zip(tr,wt)]
        t_=encender(cu/255.,[(m,fb,.85)],.4+.55*x);t_[...,:3]=np.minimum(t_[...,:3],t_[...,3:]);b=deforma((t_*255).astype(np.float32),fi+tr,fi+Qt)
        def rg(im,ce,an,d):
            R=cv2.getRotationMatrix2D((float(ce[0]),float(ce[1])),-an,1);R[:,2]+=d;return cv2.warpAffine(im,R.astype(np.float32),(W,H),flags=cv2.INTER_CUBIC).clip(0,255)
        def pierna(off,f=1.):
            d=dh+np.array(off)*k;dk=gira([K0],cad,gt,*d)[0]-K0
            S=M(c['sup']);h=M(c['hem'])+M(c['mus']);kk=[K0,K0+(20,0),K0-(0,20)];P=S+h+kk;Q=[u*.35+v*.65 for u,v in zip(gira(S,cad,gp,*d),gira(S,cad,gt,*d))]+gira(h+kk,cad,gt,*d)
            t=deforma(mu,P,Q);s=rg(pi,K0,gs,dk);return t,s,gira([a0,t0],K0,gs,*dk)
        z=x if lej is None else 0
        t1,s1,p1=pierna(sep);t0_,s0,p0=pierna((0,0));d1,f1=pie(H,W,*p0,A,k);d0,f0=pie(H,W,*p1,A+np.array(sep)*k*(.6,0),k,.75)
        lj=sobre(f0,sobre(sobre(t1,s1)*osc,d0));r_=lj;nr=sobre(f1,sobre(d1,sobre(t0_,s0)))
        r_=sobre(nr,sobre(b,r_)) # la pierna de cerca pasa por fuera del brazo
        o.append(r_)
    print(p0,LC);sale(o,len(o) if foto else n,nom,foto)
if __name__=='__main__':
    f=len(sys.argv)>2
    if sys.argv[1]=='h':hacer('h',f,'crunch-oblicuo-en-trx',(.82,10,140),[(0,(16,-4,-56,12,-10)),(.45,(12,-14,0,-10,-3)),(1,(-34,-18,82,-2,8))],(400,-900),(-22,5),31,(393,420))
    else:hacer('m',f,'crunch-oblicuo-en-trx-mujer',(.82,10,140),[(0,(6,14,-74,8,-16)),(.45,(6,4,-14,-16,-3)),(1,(-10,-8,56,-6,8))],(400,-900),(-24,4),32,(375,434))
