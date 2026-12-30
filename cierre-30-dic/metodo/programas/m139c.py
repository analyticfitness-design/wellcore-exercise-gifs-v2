"""139 M, curl martillo en polea con cuerda: la toma de Silvia traía el cable hasta el piso sin máquina. Se quita ese cable, se pone la torre real con polea baja y se lleva a 24 cps."""
import numpy as np,cv2,json
from reparar import leer,guardar
from entre24 import pre,des
from vfi import medio
from t81 import mezcla
from torre import torre,poner
H,W=752,560
F,D=leer('m/curl-martillo-en-polea-con-cuerda-mujer.webp');N=len(F)
S,E=json.load(open('m139.json'));S=np.array(S,float);E=np.array(E,float)
man={13:(338,250),14:(337,250),15:(337,250),16:(337,251),17:(339,253),18:(347,265),19:(355,278),20:(359,291),21:(365,309),22:(368,336),23:(368,359),24:(368,377),25:(364,398),26:(359,417),27:(351,433),28:(345,441),29:(339,447),31:(326,446)}
for i,p in man.items():S[i]=p
json.dump([S.tolist(),E.tolist()],open('m139.json','w'))
DX=-110;KT,TX,TY=.99,-59,5;PL=np.array([342*KT+TX,628*KT+TY])
el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def linea(p,q,g):
    m=np.zeros((H,W),np.uint8);cv2.line(m,tuple(np.round(p*16).astype(int)),tuple(np.round(q*16).astype(int)),255,g,cv2.LINE_AA,4);return m.astype(np.float32)/255
U=[(E[i]-S[i])/np.hypot(*(E[i]-S[i])) for i in range(N)]
masc=np.stack([linea(S[i]+U[i]*9,S[i]+U[i]*((745-S[i][1])/U[i][1]),12)>.02 for i in range(N)])
M=np.stack([pre(f) for f in F]).astype(np.float32)
# las piernas no se mueven: debajo de la mano cada punto se toma de los momentos en que el cable no pasa por ahí
placa=np.full((H,W,4),np.nan,np.float32)
# para cada punto solo sirven los momentos en que el herraje y la cuerda ya están más arriba
# los cuadros 0 a 14 de la toma vienen corridos hasta 13 px: no sirven para la placa ni para el movimiento
valido=np.stack([~masc[i]&(np.arange(H)[:,None]>S[i][1]+8)&(i>=15) for i in range(N)])
import warnings;warnings.simplefilter('ignore')
for y0 in range(420,H,64):
    c=M[:,y0:y0+64].copy();c[~valido[:,y0:y0+64]]=np.nan
    with np.errstate(all='ignore'):placa[y0:y0+64]=np.nanmedian(c,axis=0)
falta=np.isnan(placa[...,3]);placa=np.nan_to_num(placa)
Y,X=np.mgrid[:H,:W]
P_=placa.copy();al=P_[...,3];z=np.zeros((H,W),bool);z[665:712,246:282]=1;z[648:692,326:376]=1;z[612:648,306:346]=1
q=(cv2.morphologyEx((al>110).astype(np.uint8),cv2.MORPH_CLOSE,el(13))>0)
dentro=cv2.GaussianBlur(cv2.erode(q.astype(np.uint8),el(3)).astype(np.float32),(0,0),.7)*z
su=np.maximum(al,dentro*255)
col=(P_[...,:3]*255/np.maximum(al[...,None],1)).clip(0,255).astype(np.uint8)
col=cv2.inpaint(col,(al<60).astype(np.uint8)*255,5,cv2.INPAINT_TELEA).astype(np.float32)
propio=np.clip((al-30)/100,0,1)[...,None];col2=(P_[...,:3]*255/np.maximum(al[...,None],1)).clip(0,255)*propio+col*(1-propio)
nuevo=z&(su>al+1);P_[...,:3][nuevo]=(col2*su[...,None]/255)[nuevo];P_[...,3][nuevo]=su[nuevo]
FIG=[]
for i in range(N):
    a=M[i].copy();m=masc[i].copy()
    abajo=m&(Y>=S[i][1]+1)&(Y>=420)
    a[abajo&~falta]=placa[abajo&~falta]
    # arriba (y donde el cable nunca deja ver): si hay cuerpo a ambos lados se rellena, si no queda transparente
    resto=m&~(abajo&~falta)
    n_=np.array([-U[i][1],U[i][0]])
    lado=lambda s:cv2.warpAffine(M[i][...,3],np.float32([[1,0,s*n_[0]*9],[0,1,s*n_[1]*9]]),(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    cuerpo=resto&(lado(1)>200)&(lado(-1)>200)
    a[resto&~cuerpo]=0
    if cuerpo.any():
        b=np.dstack([cv2.inpaint(M[i][...,k].clip(0,255).astype(np.uint8),resto.astype(np.uint8)*255,4,cv2.INPAINT_TELEA) for k in range(4)]).astype(np.float32)
        a[cuerpo]=b[cuerpo]
    zt=((Y>=648)&(Y<718)&(X>=190)&(X<470))|((Y>=612)&(Y<649)&(X>=306)&(X<346))
    a[zt]=P_[zt]
    # hilos sueltos que quedan del cable
    k_,lab,st,_=cv2.connectedComponentsWithStats((a[...,3]>12).astype(np.uint8))
    a[(lab>0)&(lab!=1+int(np.argmax(st[1:,4])))]=0
    FIG.append(a.astype(np.float32))
def gr(p):return p[...,:3].mean(-1).astype(np.float32)
_s=[pre(F[0]),pre(F[16])]
T=[(gr(_s[0])[141:160,251:268],251,141),(gr(_s[1])[293:313,231:253],231,293)]
logos=[]
for i in range(N):
    a=FIG[i];g=gr(a);v=[]
    for t,x0,y0 in T:
        reg=g[y0-30:y0+30+t.shape[0],x0-30:x0+30+t.shape[1]]
        r=cv2.matchTemplate(reg,t,cv2.TM_CCOEFF_NORMED);_,sc,_,p=cv2.minMaxLoc(r);v.append(round(float(sc),2))
        if sc<.55:continue
        x,y=x0-30+p[0],y0-30+p[1];h,w=t.shape
        m=np.zeros((H,W),np.uint8);m[y:y+h,x:x+w]=(g[y:y+h,x:x+w]>62)
        piel=(a[...,0]-a[...,2])>35;m[piel]=0
        m=cv2.dilate(m,el(5));m[piel]=0
        col=a[...,:3].clip(0,255).astype(np.uint8)
        col=cv2.inpaint(col,m*255,5,cv2.INPAINT_TELEA);a[...,:3][m>0]=col[m>0]
    logos.append(v)
# el del short no se mueve: se tapa también cuando el brazo lo tapa a medias, con su propia forma
t,x0,y0=T[1];g=gr(FIG[16]) if False else t
ref=gr(_s[1]);r=cv2.matchTemplate(ref[y0-30:y0+30+t.shape[0],x0-30:x0+30+t.shape[1]],t,cv2.TM_CCOEFF_NORMED);p=cv2.minMaxLoc(r)[3];x,y=x0-30+p[0],y0-30+p[1];h,w=t.shape
forma=np.zeros((H,W),np.uint8);forma[y:y+h,x:x+w]=(t>62);forma=cv2.dilate(forma,el(5))
for i in range(N):
    a=FIG[i];piel=(a[...,0]-a[...,2])>35
    m=((forma>0)&~piel&(gr(a)>48)).astype(np.uint8)
    if m.sum():
        anillo=(cv2.dilate(forma,el(11))>0)&(forma==0)&(gr(a)<45)&(a[...,3]>250)
        if anillo.sum()>20:a[...,:3][m>0]=np.median(a[...,:3][anillo],axis=0)
print('logos',logos)
np.save('fig139.npy',np.stack(FIG))
L=np.hypot(*(S+[DX,0]-PL).T)
M_=np.float32([[1,0,DX],[0,1,0]])
import os
h=float(np.stack(FIG).sum())
MID=dict(np.load('mids_half139.npz')) if os.path.exists('mids_half139.npz') else {}
if MID.pop('h',None)!=h:
    MID={'%d_%d'%(j,(j+1)%N):np.array(medio(FIG[j],FIG[(j+1)%N],.5),np.float32) for j in range(16,31)}
    np.savez('mids_half139.npz',h=h,**MID)
pos=[31-k/2 for k in range(30)]+[16+k/2 for k in range(30)]
out=[];Dm=[];ms=[67,67,66]*20
def torre_limpia(sb):
    t=np.array(poner(torre(sb),KT,TX,TY,espejo=True),np.float32);al=t[...,3]
    col=(t[...,:3]*255/np.maximum(al[...,None],1)).clip(0,255).astype(np.uint8)
    m=(al>110).astype(np.uint8)
    nh,lab,st,_=cv2.connectedComponentsWithStats(1-m,connectivity=4)
    hueco=np.isin(lab,[q for q in range(1,nh) if st[q,4]<110])
    m[hueco]=1
    dentro=(cv2.erode(m,el(3))>0)&(al<250)
    col2=cv2.inpaint(col,(al<=110).astype(np.uint8)*255,3,cv2.INPAINT_TELEA)
    col[hueco]=col2[hueco]
    # la pata traía un filo claro
    claro=(Y>=655)&(Y<705)&(X>=375)&(X<440)&(col.min(-1)>110)&(al>0)
    col[claro]=(col[claro]*.38).astype(np.uint8)
    al=np.where(dentro|hueco,255,al)
    t[...,:3]=col*al[...,None]/255.;t[...,3]=al
    t[193:297,270:292]=t[303:304,270:292]
    return t
for p,dur in zip(pos,ms):
    j=int(p)%N;j2=(j+1)%N;t=p-int(p)
    if t==0:fig=FIG[j].copy()
    else:
        fig=np.array(MID['%d_%d'%(j,j2)],np.float32)
        # piernas quietas: debajo de la mano se deja el cuadro de la toma
        w=np.clip((Y-(max(S[j][1],S[j2][1])+14))/12.,0,1)[...,None]*(Y>=470)[...,None]
        fig=(fig*(1-w)+FIG[j]*w).astype(np.float32)
        al=fig[...,3];m=(al>80).astype(np.uint8)
        nh,lab,st,_=cv2.connectedComponentsWithStats(1-m,connectivity=4)
        m[np.isin(lab,[q for q in range(1,nh) if st[q,4]<60])]=1
        sx,sy=S[j]*(1-t)+S[j2]*t
        herraje=(Y>sy-52)&(Y<sy+3)&(X>sx-18)&(X<sx+14)
        dentro=(cv2.erode(m,el(3))>0)&(al<252)&~herraje
        if dentro.any():
            col=(fig[...,:3]*255/np.maximum(al[...,None],1)).clip(0,255).astype(np.uint8)
            col=np.where((al>80)[...,None],col,cv2.inpaint(col,(al<=80).astype(np.uint8)*255,3,cv2.INPAINT_TELEA))
            fig[...,:3][dentro]=col[dentro];fig[...,3][dentro]=255
    s_=S[j]*(1-t)+S[j2]*t+[DX,0]
    l=np.hypot(*(s_-PL));sb=55*(l-L.min())/(L.max()-L.min())
    fig=cv2.warpAffine(fig,M_,(W,H))
    u=(PL-s_)/np.hypot(*(PL-s_))
    c=linea(s_-u*1,PL,3)[...,None];b=linea(s_-u*1+[-.5,-.2],PL+[-.5,-.2],1)[...,None]
    cab=np.dstack([np.full((H,W),v,np.float32) for v in(40,40,43,255)])*c
    cab=mezcla(np.dstack([np.full((H,W),v,np.float32) for v in(120,120,124,255)])*b*.45,cab)
    f=des(mezcla(cab,fig,torre_limpia(float(np.clip(sb,0,55)))).clip(0,255))
    if not out:
        # huequito en la mano de la portada
        r=f[332:350,240:258];al=r[...,3]
        h_=(cv2.morphologyEx((al>200).astype(np.uint8),cv2.MORPH_CLOSE,el(9))>0)&(al<250)
        col=cv2.inpaint(np.ascontiguousarray(r[...,:3]),h_.astype(np.uint8)*255,3,cv2.INPAINT_TELEA);r[...,:3][h_]=col[h_];r[...,3][h_]=255
        print('hueco',int(h_.sum()))
    if out and np.array_equal(out[-1],f):Dm[-1]+=dur
    else:out.append(f);Dm.append(dur)
guardar(out,Dm,'r81/curl-martillo-en-polea-con-cuerda-mujer.webp',q=80)
print(len(out),'cuadros',sum(Dm),'ms; PL',PL)
