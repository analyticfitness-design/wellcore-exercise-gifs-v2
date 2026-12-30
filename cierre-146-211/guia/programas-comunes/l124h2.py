"""124 H, elevación lateral cruzada: la toma de Dann de la elevación lateral en polea (el cable ya cruza por delante) con la torre real y el cable hasta su polea."""
import numpy as np,cv2,json
from PIL import Image
from reparar import leer,guardar
from entre24 import pre,des
from t81 import mezcla
from torre import torre,poner
H,W=752,560
F,D=leer('m/elevacion-lateral-en-polea.webp');P=np.array(json.load(open('p124.json')),float)
S=P+np.array([-3,9.]);KT,TX,TY=.88,-8,78;PL=np.array([218*KT+TX,628*KT+TY])
L=np.hypot(*(S-PL).T);sube=55*(L-L.min())/(L.max()-L.min())
el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def linea(p,q,g):
    m=np.zeros((H,W),np.uint8);cv2.line(m,tuple(np.round(p*16).astype(int)),tuple(np.round(q*16).astype(int)),255,g,cv2.LINE_AA,4);return m.astype(np.float32)/255
# el rojo de la toma salta entre momentos: se quita y se pone uno parejo que sigue al hombro y sube con el brazo
def centro(i):
    a=F[i].astype(np.float32);R,G=a[...,0],a[...,1];w=np.clip(((R-G)/(R+1)-.45)/.2,0,1)*(a[...,3]>200)*(R>90)
    m=np.zeros_like(w);m[185:300,355:450]=1;w*=m;y,x=np.where(w>0);return np.array([(x*w[y,x]).sum(),(y*w[y,x]).sum()])/w[y,x].sum()
C=np.array([centro(i) for i in range(len(F))]);C=np.array([C[np.clip(np.arange(i-3,i+4),0,48)].mean(0) for i in range(49)])
C[:3]=C[3];C[-3:]=C[-4];C=np.array([C[np.clip(np.arange(i-2,i+3),0,48)].mean(0) for i in range(49)])
alto=np.clip((S[0,1]-S[:,1])/(S[0,1]-S[:,1].min()),0,1);alto=np.array([alto[np.clip(np.arange(i-2,i+3),0,48)].mean() for i in range(49)])
Yr,Xr=np.mgrid[:H,:W].astype(np.float32)
def rojo(a,i):
    f=a.astype(np.float32);R,G,B=f[...,0].copy(),f[...,1].copy(),f[...,2].copy();cx,cy=C[i]
    cerca=np.clip((52-np.hypot(Xr-cx,Yr-cy))/10,0,1)*(a[...,3]>0)
    q=np.clip(((R-G)/(R+1)-.36)/.11,0,1)*cerca*(R>70)
    piel=np.dstack([R*.96,R*.665,R*.52]);f[...,:3]+=(piel-f[...,:3])*q[...,None]
    d=S[i]-np.array([372,222.]);d/=np.hypot(*d);u_=(Xr-cx)*d[0]+(Yr-cy)*d[1];v_=-(Xr-cx)*d[1]+(Yr-cy)*d[0]
    M_=np.clip(1.6*(1-np.hypot(u_/28,v_/18)),0,1)
    R2=f[...,0];es=np.clip((R2-70)/40,0,1)*np.clip(((R2-f[...,2])/(R2+1)-.2)/.12,0,1)*(a[...,3]>200)
    M_=cv2.GaussianBlur((M_*es).astype(np.float32),(0,0),2.2)*(.5+.42*alto[i])
    tinte=np.dstack([np.minimum(255,R2*1.1),R2*.2,R2*.16]);f[...,:3]+=(tinte-f[...,:3])*M_[...,None]
    return f.clip(0,255).round().astype(np.uint8)
def agarre(a,i,u):
    # fuera la barra gris suelta que la toma trae junto al agarre, y las correas vuelven a ser macizas
    x,y=S[i];v=a.astype(np.int16);X_=Xr-x;Y_=Yr-y
    ven=(X_>-8)&(X_<48)&(Y_>-48)&(Y_<16);n=X_*u[1]-Y_*u[0]
    nucleo=(abs(v[...,0]-84)<=5)&(abs(v[...,1]-84)<=5)&(abs(v[...,2]-85)<=5)&ven&(n>4.8)&(n<14)&(v[...,3]>200)
    if nucleo.sum()>12:
        hh,ed=np.histogram(n[nucleo],bins=30,range=(4.8,14));n0=float(ed[hh.argmax()]+.15)
    else:n0=10.
    quita=ven&(abs(n-n0)<=2.9)&(n>(6. if n0>=9.2 else 3.6))&(v[...,:3].max(2)>55)&(v[...,3]>0)&(np.ptp(v[...,:3],axis=2)<22)
    if n0<9.2:
        # aquí la barra suelta va montada sobre la correa de abajo: se le pone el color de la correa en vez de borrarla
        a[...,:3][quita]=(33,30,32);a[...,3][quita&(abs(n-n0)>1.9)]=a[...,3][quita&(abs(n-n0)>1.9)]//2
        quita=np.zeros_like(quita)
    print(i,n0,end='; ')
    a[...,3][quita]=0
    oscuro=(a[...,:3].max(2)<100)&ven&(a[...,3]>110)
    a[...,3][oscuro]=np.minimum(255,a[...,3][oscuro].astype(int)*2)
    cerca=(cv2.dilate(quita.astype(np.uint8),el(7))>0)&ven
    a[...,3][cerca]=cv2.medianBlur(a[...,3].copy(),5)[cerca]
    a[...,3][ven&((X_*u[0]+Y_*u[1])>5)&(n>3.5)&(n<20)]=0
    k,lab,st,_=cv2.connectedComponentsWithStats((a[...,3]>20).astype(np.uint8))
    for j in range(1,k):
        if st[j,4]<40:a[...,3][lab==j]=0
    return a
def fino(S_,al):
    m=(al>60).copy();m[:600]=0;m[:,135:]=0;y,x=np.where(m)
    A=np.polyfit(y,x,1);k=np.abs(np.polyval(A,y)-x)<8;A=np.polyfit(y[k],x[k],1)
    fin=np.array([np.polyval(A,760),760.]);return fin,(fin-S_)/np.hypot(*(fin-S_))
V=[fino(S[i],F[i][...,3]) for i in range(len(F))]
# placa limpia: las piernas no se mueven; cada punto se toma de los momentos en que el cable viejo no pasa por ahí
ex=np.stack([linea(S[i]+V[i][1]*4,V[i][0],25)>.1 for i in range(len(F))])
M=F.astype(np.float32);placa=np.zeros((H,W,4),np.float32)
for y0 in range(0,H,94):
    c=M[:,y0:y0+94].copy();c[ex[:,y0:y0+94]]=np.nan
    with np.errstate(all='ignore'):
        import warnings;warnings.simplefilter('ignore');placa[y0:y0+94]=np.nan_to_num(np.nanmedian(c,axis=0))
# raya suelta en el muslo que trae la toma
raya=(linea(np.array([363,489.]),np.array([405,454.]),6)>.05)
placa[...,:3][raya]=cv2.inpaint(placa[...,:3].round().astype(np.uint8),raya.astype(np.uint8)*255,3,cv2.INPAINT_TELEA)[raya]
Image.fromarray(placa.round().astype(np.uint8)).save('placa124.png')
Y,X=np.mgrid[:H,:W]
# la subida se corta cuando el brazo queda a la altura del hombro (cuadro 10) y se baja por el mismo camino, a 24 cps
TOPE=10
from entre24 import flujo,medio
FIG=[];ALTO=np.clip((S[0,1]-S[:,1])/(S[0,1]-S[TOPE,1]),0,1)
alto=ALTO
for i in range(TOPE+1):
    fin,u=V[i];a=agarre(rojo(F[i].copy(),i),i,u)
    banda=linea(S[i]+u*9,fin,17)>.1
    a[banda|raya]=placa.round().astype(np.uint8)[banda|raya]
    al=a[...,3]
    grueso=cv2.dilate(cv2.morphologyEx((al>60).astype(np.uint8),cv2.MORPH_OPEN,el(15)),el(5))>0
    dot=(X-S[i][0])*u[0]+(Y-S[i][1])*u[1];per=np.abs((X-S[i][0])*u[1]-(Y-S[i][1])*u[0])
    a[...,3][(al>0)&~grueso&(dot>9)&(per<46)]=0
    FIG.append(pre(a))
np.save('fig124.npy',np.stack(FIG))
m=np.array([np.abs(FIG[j+1]-FIG[j]).mean() for j in range(TOPE)]);m=m+.15*m.mean();cum=np.r_[0,np.cumsum(m)];cum/=cum[-1]
ease=lambda t:.5-.5*np.cos(np.pi*t)
R=[0.]*6+[float(ease((k+1)/30)) for k in range(30)]+[1.]*18+[float(ease(1-(k+1)/36)) for k in range(36)]+[0.]*6
assert len(R)==96
FL={};hechos={};POS={};PP=[];out=[];Dm=[];ms=[42,42,41]*32
for x,dur in zip(R,ms):
    j=min(max(np.searchsorted(cum,x,'right')-1,0),TOPE-1);t=min(max((x-cum[j])/(cum[j+1]-cum[j]),0),1)
    if t>.999 and j<TOPE-1:j+=1;t=0.
    key=(int(j),round(float(t),3))
    if key not in hechos:
        if .001<t<.999 and j not in FL:FL[j]=flujo(FIG[j],FIG[j+1])
        fig=medio(FIG[j],FIG[j+1],t,FL.get(j))
        s_=S[j]*(1-t)+S[j+1]*t
        u=V[j][1]*(1-t)+V[j+1][1]*t;u=u/np.hypot(*u);fig=np.array(fig,np.float32)
        # restos sueltos o hilos que deja el cuadro intermedio
        al=fig[...,3];grueso=cv2.dilate(cv2.morphologyEx((al>60).astype(np.uint8),cv2.MORPH_OPEN,el(15)),el(5))>0
        fig[(al>0)&~grueso&((X-s_[0])*u[0]+(Y-s_[1])*u[1]>9)&(np.abs((X-s_[0])*u[1]-(Y-s_[1])*u[0])<46)]=0
        k_,lab,st,_=cv2.connectedComponentsWithStats((fig[...,3]>12).astype(np.uint8))
        fig[(lab>0)&(lab!=1+int(np.argmax(st[1:,4])))]=0
        sb=55*(np.hypot(*(s_-PL))-L.min())/(L.max()-L.min())
        c=linea(s_,PL,4)[...,None];b=linea(s_+np.array([-.6,-.6]),PL+np.array([-.6,-.6]),1)[...,None]
        cab=np.dstack([np.full((H,W),v,np.float32) for v in(76,76,79,255)])*c
        cab=mezcla(np.dstack([np.full((H,W),v,np.float32) for v in(132,132,136,255)])*b*.7,cab)
        hechos[key]=des(mezcla(cab,fig,poner(torre(float(np.clip(sb,0,55))),KT,TX,TY)).clip(0,255));POS[key]=s_.tolist()
    f=hechos[key]
    if out and np.array_equal(out[-1],f):Dm[-1]+=dur
    else:out.append(f);Dm.append(dur);PP.append(POS[key])
guardar(out,Dm,'r81/elevacion-lateral-cruzada-en-polea.webp')
json.dump(Dm,open('d124.json','w'));json.dump(PP,open('pp124.json','w'))
print(len(out),'cuadros',sum(Dm),'ms; poses',sorted(hechos)[:3],'...')
