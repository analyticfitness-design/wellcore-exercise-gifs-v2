"""97 H: la toma aprobada de fondos con lastre de Dann, sin disco ni cadena. La pierna de atrás, que el disco tapaba,
es la de adelante corrida hacia atrás y en sombra. La máquina es la de la toma."""
import numpy as np,cv2,json
from reparar import leer,guardar
F,D=leer('r81/fondos-de-pecho-con-lastre.webp');P=json.load(open('p97.json'));H,W=F.shape[1:3]
Y,X=np.mgrid[:H,:W]
el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def gr(a):
    al=a[...,3:]/255.;return cv2.cvtColor((a[...,:3]*al+np.array([255,0,255])*(1-al)).astype(np.uint8),cv2.COLOR_RGB2GRAY)
G=[gr(a) for a in F]
T=G[0][612:668,478:534];K=[]
for i in range(len(F)):
    R=G[i][540:900,430:600];r=cv2.matchTemplate(R,T,cv2.TM_CCOEFF_NORMED);_,v,_,l=cv2.minMaxLoc(r);K.append((430+l[0]-478,540+l[1]-612))
K=np.array(K,float);K=np.array([np.median(K[np.clip(np.arange(i-1,i+2),0,48)],0) for i in range(49)])
# orilla izquierda del muslo de atrás en cada momento
def orilla(i):
    o=F[i].astype(int);y=int(P[i][1])-154;f=(o[y,390:470,3]>200)&((o[y,390:470,0]-o[y,390:470,2])>28)
    return 390+int(np.argmax(f))
O=np.array([orilla(i) for i in range(49)],float);O=np.array([O[np.clip(np.arange(i-2,i+3),0,48)].mean() for i in range(49)])
CORRE=66
FRENTE=np.array([(468,560),(468,585),(470,605),(473,625),(479,645),(488,660),(502,669),(520,674),(540,676)],float)
PIERNA=np.array([(415,578),(474,578),(476,640),(486,660),(478,667),(462,668),(446,664),(432,656),(422,643),(417,628),(414,612),(413,598),(414,585)],float)
BARRA=np.zeros((H,W),np.uint8);cv2.fillPoly(BARRA,[np.array([(336,452),(546,461),(546,485),(336,477)],np.int32)],1)
SUBE=12
def sprite():
    f=F[0].astype(np.float32)
    iz=np.interp(np.arange(H),FRENTE[:,1],FRENTE[:,0])
    bajo=np.interp(np.arange(W),[0,490,510,528,546,566],[702,700,688,674,660,646])
    m=np.clip((X-iz[:,None])/1.6+.5,0,1)*(X<=566)*(Y>=560)*np.clip(bajo[None,:]-Y+.5,0,1)
    al=f[...,3]*m
    rgb=f[...,:3]*np.array([.75,.68,.65],np.float32)
    p=np.dstack([rgb*(al[...,None]/255.),al]).astype(np.float32)
    return cv2.GaussianBlur(p,(0,0),.7)
SPRITE=sprite()
def una(i):
    a=F[i].copy();cx,cy=P[i][0],P[i][1];dx,dy=K[i];v=a.astype(int);hem=int(round(cy))-160
    # 1. disco (lo que es piel se queda)
    skin=(v[...,0]-v[...,2]>28)&(v[...,0]>60)
    zona=((((X-cx)/90.)**2+((Y-cy)/112.)**2)<=1)&(X>=380)&(Y<1006)
    quita=zona&~skin&(a[...,3]>0)
    # 2. cadena y argollas sobre el pantalón: negro sobre negro
    gris=(np.ptp(v[...,:3],axis=2)<22)&(v[...,:3].max(2)>46)&(a[...,3]>0)
    col=(X>=404)&(X<=478)&(Y>=492)&(Y<hem+4)
    m=cv2.morphologyEx((col&gris).astype(np.uint8),cv2.MORPH_CLOSE,el(9))
    k,lab,st,_=cv2.connectedComponentsWithStats(m)
    m=np.isin(lab,[j for j in range(1,k) if st[j,4]>35]).astype(np.uint8)
    m=cv2.dilate(m,el(7))&(a[...,3]>0).astype(np.uint8)
    tmp=a[...,:3].copy();tmp[(Y>=hem)&(Y<hem+30)&(X>=396)&(X<484)]=(17,15,15)
    rgb=cv2.inpaint(tmp,m*255,5,cv2.INPAINT_TELEA);a[...,:3][m>0]=rgb[m>0]
    a[...,3][quita]=0
    # puntas de las argollas que asoman bajo la barra
    # 3. pierna de atrás: una sola, entera, la de adelante del primer momento, por detrás de todo
    hem=int(round(cy))-160;off=O[i]-O[0]
    t=np.clip((Y-hem)/80.,0,1);corrx=off*(1-t)+dx*t
    mx=(X-corrx+CORRE).astype(np.float32);my=(Y-dy+SUBE).astype(np.float32)
    atr=cv2.remap(SPRITE,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    atr[Y<hem]=0
    borde=np.interp(np.arange(H),FRENTE[:,1]+dy,FRENTE[:,0]+dx)
    atras=(X<borde[:,None]+1)&(Y>=hem)&(Y<cy-30)&(X>=380)
    limpia=atras
    peso=np.where(limpia,np.clip((X-borde[:,None])/1.6+.5,0,1),1.)
    al=a[...,3]/255.*peso;be=atr[...,3]/255.*(1-al)
    A=al+be
    a[...,:3]=np.where(A[...,None]>0,(a[...,:3]*al[...,None]+atr[...,:3]*255./np.maximum(atr[...,3:],1)*be[...,None])/np.maximum(A,1e-4)[...,None],0).clip(0,255).round()
    a[...,3]=(A*255).round()
    fila=a[hem-6,394:470,3]>200;orilla=394+int(np.argmax(fila))
    fuera=np.clip((X-(orilla+2.2-(Y-hem)*.06))/1.2+.5,0,1)
    zf=(Y>=hem-1)&(Y<hem+70)&(X<orilla+10)&(X>=384)
    a[...,3][zf]=(a[...,3][zf]*fuera[zf]).astype(np.uint8)
    hilo_=(X>=394)&(X<orilla+22)&(Y>=hem-5)&(Y<hem+1)&(a[...,0]>55)
    a[...,:3][hilo_]=(a[...,:3][hilo_]*.3).astype(np.uint8)
    # borde sin dientes donde estaba el disco
    al=a[...,3].astype(np.float32)
    cerca=(cv2.dilate(quita.astype(np.uint8),el(9))>0)&(X>=384)&(Y<cy-30)&(Y>hem-20)
    liso=cv2.GaussianBlur(al,(0,0),2.6);liso=np.clip((liso-128)*2.6+128,0,255)
    a[...,3][cerca]=np.minimum(al[cerca],liso[cerca]).astype(np.uint8)
    # filo de la rodilla de adelante, sin dientes
    al=a[...,3].astype(np.float32)
    zr=(X>=int(470+dx))&(X<int(575+dx))&(Y>=int(610+dy))&(Y<int(720+dy))
    ab=cv2.morphologyEx(al.astype(np.uint8),cv2.MORPH_OPEN,el(9)).astype(np.float32)
    ab=np.clip((cv2.GaussianBlur(ab,(0,0),2.4)-128)*2.4+128,0,255)
    a[...,3][zr]=np.minimum(al[zr],ab[zr]).astype(np.uint8)
    med=cv2.medianBlur(a,7);junta=zr&(X<borde[:,None]+9)&(X>borde[:,None]-7);a[junta]=med[junta]
    # 4. base y poste quietos: se toman de un momento en que el disco no los toca
    a[930:1050,376:592]=F[0][930:1050,376:592]
    _t=np.clip((np.arange(512,900)-640)/260.,0,1)[:,None,None]
    a[512:900,330:396]=(F[0][600:601,330:396]*(1-_t)+F[0][905:906,330:396]*_t+.5).astype(np.uint8);a[900:962,330:396]=F[0][900:962,330:396]
    # el brillo rojo de la toma que se monta sobre la barra
    v3=a.astype(int);b0=F[0].astype(int)
    roja=(BARRA>0)&((v3[...,0]-v3[...,1])>10)&((b0[...,0]-b0[...,1])<12)&(b0[...,3]>200)
    roja=(cv2.dilate(roja.astype(np.uint8),el(5))>0)&(BARRA>0)&(b0[...,3]>200)
    a[roja]=F[0][roja]
    v2=a.astype(int);ar=(X>=412)&(X<=468)&(Y>=476)&(Y<528)&((v2[...,3]<250)|(v2[...,:3].max(2)>38))&~(((v2[...,0]-v2[...,2])>28)&(v2[...,0]>60))
    ar&=cv2.erode((F[24 if i<12 or i>36 else i][...,3]>-1).astype(np.uint8),el(3))>0
    ar&=cv2.morphologyEx((a[...,3]>200).astype(np.uint8),cv2.MORPH_CLOSE,el(15))>0
    a[...,:3][ar]=(15,13,13);a[...,3][ar]=255
    # hilos sueltos junto al dobladillo y restos
    hilo=(X>=388)&(X<430)&(Y>=hem-30)&(Y<hem+14)&~(cv2.morphologyEx((a[...,3]>60).astype(np.uint8),cv2.MORPH_OPEN,el(7))>0)
    a[...,3][hilo]=0
    k,lab,st,_=cv2.connectedComponentsWithStats((a[...,3]>30).astype(np.uint8))
    for j in range(1,k):
        if st[j,4]<900:a[...,3][lab==j]=0
    return a
if __name__=='__main__':
    out=[una(i) for i in range(len(F))]
    guardar(out,D,'r81/fondos-pecho.webp');print('ok',len(out))
