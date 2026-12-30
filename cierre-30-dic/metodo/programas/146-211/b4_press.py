# 165 press cerrado hombre: con el brazo casi recto, el codo se une con un contorno continuo
import sys,numpy as np,cv2
_a=sys.argv[1:];sys.argv=['x']
from a2_cerrado import *
from a2_cerrado import _t
def unir(U,F,S,E,Hm,k,banda=24):
    if k<=0:return U,F
    d=(Hm-S)/np.linalg.norm(Hm-S);g=np.degrees(np.arctan2(d[0],-d[1]))   # giro para dejar el brazo vertical
    R=cv2.getRotationMatrix2D((float(E[0]),float(E[1])),float(g),1.0).astype(np.float32);Ri=cv2.invertAffineTransform(R)
    rot_=lambda p,M,fl=cv2.INTER_CUBIC:cv2.warpAffine(p.astype(np.float32),M,(W,H),flags=fl).clip(0,255)
    u=rot_(U,R);f=rot_(F,R);ex,ey=int(round(E[0])),int(round(E[1]))
    for p in (u,f):   # motas oscuras que venian pegadas a las piezas
        lum_=p[...,:3].max(-1)/np.maximum(p[...,3]/255,.05);m=(lum_<62)&(p[...,3]>20)&(np.abs(Y-ey)<banda+6)&(np.abs(X-ex)<34);p[cv2.dilate(m.astype(np.uint8),np.ones((3,3)))>0]=0
    A=np.maximum(u[...,3],f[...,3])
    def bordes(y):
        c=np.nonzero(A[y,ex-32:ex+33]>110)[0]+ex-32
        if len(c)==0:return None
        # tramo conectado mas largo
        cortes=np.split(c,np.nonzero(np.diff(c)>2)[0]+1);c=max(cortes,key=len)
        i0,i1=c[0],c[-1];return i0-(A[y,i0]/255-.5),i1+(A[y,i1]/255-.5)
    ya,yb=ey-banda,ey+banda;ys=np.arange(ya,yb+1)
    B={}
    for y0 in (ya,yb):
        q=[bordes(y0+dy) for dy in range(-4,5)];q=np.array([v for v in q if v is not None]);dy=np.arange(-4,5)[:len(q)]
        fit=[np.polyfit(dy,q[:,j],1) for j in (0,1)];B[y0]=[(c[1],np.clip(c[0],-.35,.35)) for c in fit]
    t=(ys-ya)/(yb-ya);L=np.zeros((len(ys),2))
    for j in (0,1):
        (p0,m0),(p1,m1)=B[ya][j],B[yb][j];n=yb-ya
        L[:,j]=(2*t**3-3*t**2+1)*p0+(t**3-2*t**2+t)*m0*n+(-2*t**3+3*t**2)*p1+(t**3-t**2)*m1*n
    M=np.zeros((H*4,W*4),np.uint8);x3=np.arange(3,0,-1);x4=np.arange(1,4)
    Lx=np.r_[L[0]-x3[:,None]*np.array([B[ya][0][1],B[ya][1][1]]),L,L[-1]+x4[:,None]*np.array([B[yb][0][1],B[yb][1][1]])];yx=np.arange(ya-3,yb+4)
    poli_=np.r_[np.c_[Lx[:,0],yx],np.c_[Lx[::-1,1],yx[::-1]]];cv2.fillPoly(M,[np.round(poli_*4+1.5).astype(np.int32)],255);M=cv2.resize(M,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255;M=cv2.GaussianBlur(M,(0,0),.5)
    zb=np.clip((Y-(ya-2))/4,0,1)*np.clip(((yb+2)-Y)/4,0,1)*(np.abs(X-ex)<40)
    # color: antebrazo arriba del codo, brazo abajo, con paso suave
    wf=np.clip((ey+4-Y)/20,0,1)[...,None]
    cj=(slice(max(0,ey-44),min(H,ey+45)),slice(max(0,ex-48),min(W,ex+49)))
    def lleno(p):
        d_=des(p);falta=((d_[...,3]<200)).astype(np.uint8);o_=np.zeros((H,W,3),np.float32);o_[cj]=cv2.inpaint(d_[cj][...,:3].copy(),falta[cj],5,cv2.INPAINT_TELEA);return o_,np.clip((p[...,3]-120)/110,0,1)[...,None]
    cu_,au=lleno(u);cf,af=lleno(f)
    wu=(1-wf)*au;wfa=wf*af;s=wu+wfa;col=np.where(s>1e-3,(cu_*wu+cf*wfa)/np.maximum(s,1e-3),0)
    hueco=((s[...,0]<=.05)&(M>0)).astype(np.uint8)
    if hueco.any():
        base=np.where(s>.05,col,0).astype(np.uint8);relleno=np.zeros((H,W,3),np.float32);relleno[cj]=cv2.inpaint(base[cj],((s[...,0]<=.05)).astype(np.uint8)[cj],4,cv2.INPAINT_TELEA);col=np.where(hueco[...,None]>0,relleno,col)
    J=np.dstack([col*M[...,None],M*255]).astype(np.float32)
    Zr=((Y>=ya)&(Y<=yb)&(np.abs(X-ex)<40)).astype(np.float32)
    Zb=(cv2.warpAffine(Zr,Ri,(W,H),flags=cv2.INTER_LINEAR)>.25).astype(np.uint8);Zs=cv2.erode(Zb,np.ones((3,3))).astype(np.float32)[...,None];Zb=Zb.astype(np.float32)[...,None]
    J=rot_(J,Ri);N=sobre(F,U)*(1-k)+J*k;U2=U*(1-Zb)+N*Zb;F2=F*(1-Zs)
    return U2.astype(np.float32),F2.astype(np.float32)
def escena2(f,lv=None,arregla=True):
    global_=C_
    C,(dc,cc),(dl,cl)=global_;ph=np.radians(7+(F1-7)*f);el=lambda S,k:S+k*np.array([62*np.sin(ph),-74*np.cos(ph)])
    EN,EF=el(SN,1.),el(SF,.86);th=np.radians(-3+3*f);gn=EN+(92-6*f)*np.array([np.sin(th),-np.cos(th)]);V=np.array([127,-26-(gn[1]-256)*.15]);gf=gn+V*.315
    b1=pon(pz(PBF),PBF[1],PBF[2],SF,EF,1.);a1=pon(pz(PAF),PAF[1],PAF[2],EF,gf,.95);b2=pon(pz(PB),PB[1],PB[2],SN,EN,1.);a2=pon(pz(PA),PA[1],PA[2],EN,gn,1.)
    k=float(np.clip((44-(10+118*f))/16,0,1)) if arregla else 0.
    b2,a2=unir(b2,a2,SN,EN,gn,k);b1,a1=unir(b1,a1,SF,EF,gf,k)
    A,B=gn-V*.57,gn+V*.86;s=.62
    z=sobre(a1,b1);z=sobre(C,z);z=sobre(b2,z)
    if lv is not None:
        luces(z*0,(z[...,0]*0,)*2,0.);mn=pon(np.repeat(_t['n'][...,None],4,2)*255,PB[1],PB[2],SN,EN,1.)[...,0]/255;ml_=pon(np.repeat(_t['l'][...,None],4,2)*255,PBF[1],PBF[2],SF,EF,1.)[...,0]/255
        z=luces(z,(mn,ml_*(1-C[...,3]/255)*(1-b2[...,3]/255*(1-k))*(1-a1[...,3]/255*.6)),lv)
    an=np.hypot((X-gf[0])/15,(Y-gf[1]+1)/17)<1;ml=a1*cv2.GaussianBlur(an.astype(np.float32),(0,0),.6)[...,None]
    z=sobre(esc(dl,cl,s,B),z);z=sobre(ml,sobre(tubo(A,B,False),z));z=sobre(a2,z)
    return np.round(sobre(esc(dc,cc,s,A),z)).clip(0,255)
C_=(placa(),cerca(),lejos())
if __name__=='__main__':
    n=108;r=recorrido(n,.41,.08,.46)
    if _a and _a[0]=='foto':
        L=[int(v) for v in _a[1:]];o=[sale(escena2(1-r[j],.4+.6*r[j]+.02*np.sin(j*1.3))) for j in L]
        from PIL import Image
        G=Image.new('RGB',(len(L)*480,720),(150,200,150))
        for i,x in enumerate(o):
            q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(x));G.paste(q.crop((180,200,340,440)).resize((480,720),3).convert('RGB'),(480*i,0))
        G.save('v/b4_pf.png');sys.exit()
    import os,time;t0=time.time();os.makedirs('/tmp/b4_pr',exist_ok=True)
    for j in range(n):
        p=f'/tmp/b4_pr/{j}.npy'
        if not os.path.exists(p):
            if time.time()-t0>40:break
            np.save(p,sale(escena2(1-r[j],.4+.6*r[j]+.02*np.sin(j*1.3))))
    m=len(os.listdir('/tmp/b4_pr'));print(m)
    if m==n:guardar(np.stack([np.load(f'/tmp/b4_pr/{j}.npy') for j in range(n)]),[42,42,41]*(n//3),'rG/press-banca-con-barra-cerrado.webp',90)
