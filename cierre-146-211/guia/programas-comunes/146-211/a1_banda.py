"""146 curl con banda: el curl en polea sin barra ni cable; la banda va de mano a mano y baja a los pies. python3 a1_banda.py h|m [ver]"""
import sys
from a1_base import *
K=dict(h=dict(src='curl-biceps-en-polea',ix=[0,2,4,6,8,11,13,21,24],sal='curl-de-biceps-con-banda',
  #        bola izq    codo izq   mano izq   centro     mano der   codo der   bola der
  bar={0:[(176,330),(215,352),(248,350),(308,350),(362,345),(388,338),(421,328)],4:[(180,320),(222,342),(262,340),(318,338),(376,333),(405,326),(431,316)],8:[(187,275),(225,298),(275,300),(332,298),(385,297),(410,293),(450,279)],
   11:[(190,209),(233,229),(281,236),(340,236),(396,234),(423,231),(456,224)],14:[(186,167),(233,188),(278,196),(335,196),(395,195),(420,195),(451,187)],18:[(171,129),(219,149),(269,160),(325,160),(382,162),(408,160),(435,151)],24:[(168,123),(213,143),(267,159),(325,156),(378,155),(409,151),(433,147)]},
  borra={13:[[(355,196),(381,196),(382,204),(374,212),(362,218),(352,218)],[(331,221),(349,219),(350,236),(342,238),(337,231),(331,230)]],11:[[(330,222),(345,222),(345,232),(331,230)]]},osc={8:(284,44,250),9:(285,20,222),10:(285,20,216)},rb=17,limpio=8,hom=(150,236,250),base=11,cable=0,cab={0:[(310,360),(318,440),(339,650)],8:[(332,300),(336,420),(345,650)],11:[(340,240),(339,420),(345,650)],14:[(335,200),(339,420),(345,650)],18:[(325,165),(333,420),(345,610)],24:[(325,165),(333,420),(345,610)]}))
K['m']=dict(src='curl-biceps-en-polea-mujer',ix=[0,2,3,5,6,7,12],sal='curl-de-biceps-con-banda',
  al={0:(1.025,-6,153),2:(1.016,-4,154),3:(1.012,-2,155),5:(1.008,1.5,157),6:(1.004,2.5,157.5),7:(1.,4,158),12:(1.,0,158)},
  bar={0:[(180,340),(227,344),(246,344),(307,344),(361,344),(383,343),(410,338)],2:[(188,327),(237,333),(259,335),(318,332),(372,335),(395,331),(421,326)],3:[(195,300),(248,306),(274,312),(331,308),(390,310),(408,306),(434,299)],
   5:[(195,250),(255,254),(281,257),(344,255),(396,255),(420,250),(448,243)],6:[(200,206),(256,217),(284,220),(341,219),(397,221),(421,216),(449,209)],7:[(196,176),(244,188),(276,193),(333,192),(392,195),(414,193),(439,186)],12:[(165,122),(219,136),(246,139),(306,143),(360,143),(382,143),(408,142)]},
  osc={5:(264,16,222)},rb=15,quieta=(3,5),limpio=5,hom=(150,214,250),base=7,cable=0,cab={0:[(306,353),(312,480),(325,750)],2:[(319,345),(320,480),(328,750)],3:[(331,319),(331,480),(331,750)],5:[(343,262),(342,480),(341,745)],6:[(340,225),(345,400),(355,700)],7:[(336,202),(343,360),(359,672)],12:[(309,151),(327,360),(358,669)]},
  corte={0:296,2:296,3:278,12:278},bx=296,codoi={0:(212,250),12:(212,250)},codod={0:(328,245),12:(333,250)},pu=(11,14),fu=(8,11),sale=(15,15),zap=640,torso=[(250,125),(335,125),(345,150),(343,198),(326,212),(318,235),(316,262),(321,290),(335,360),(205,360),(232,285),(238,250),(235,205),(240,160)],
  filo=[345,330,318,320,323,338],ei={0:(212,250),3:(212,250),5:(208,244),6:(210,250),12:(212,250)},ed={0:(328,243),7:(328,249),12:(333,247)},rai={0:[19,10],3:[19,10],5:[21,11],6:[19,10],12:[19,10]},rad={0:[17,15],3:[17,15],5:[14,11],12:[14,10]},reloj={0:(344,315),2:(354,307),3:(363,290),5:(370,264),6:(371,237),7:(368,219),12:(352,183)},
  mus=[[(204,165),(218,168),(222,190),(215,214),(204,205),(200,185)],[(326,195),(336,190),(338,212),(330,222),(324,210)]],logos=[(250,158,10),(241,283,10)])
def alinea(c,i,p):
    a=c['al'];s,dx,y0=[np.interp(i,sorted(a),[a[k][j] for k in sorted(a)]) for j in range(3)];p=np.array(p,float);return np.stack([(p[...,0]-245)*s+245+dx,(p[...,1]-y0)*s+158],-1)
def prepara(q):
    c=dict(K[q]);F=carga(c['src'],c['ix'])
    if 'al' in c:
        o=[]
        for f,i in zip(F,c['ix']):
            (a,b),(d,_),(_,e)=alinea(c,i,[(0,0),(1,0),(0,1)]);p=cv2.warpAffine(pre(f),np.float32([[d-a,0,a],[0,e-b,b]]),(560,752),flags=cv2.INTER_CUBIC).clip(0,255);o.append(des(p))
        F=np.stack(o)
        for k in('bar','cab'):c[k]={i:alinea(c,i,v) for i,v in c[k].items()}
        c['reloj']={i:alinea(c,i,v) for i,v in c['reloj'].items()}
        Y,X=np.mgrid[:752,:560]
        for f,i in zip(F,c['ix']):
            for x,y,r in c['logos']:
                if i>7 and y<200:continue
                m=(np.hypot(X-x,Y-y)<r)&gris(f,60)&(f[...,:3].min(-1)>48);f[:]=tapa(f,cv2.dilate(m.astype(np.uint8),np.ones((3,3)))>0,3)
    return c,F
def sigue(F,c):
    """corrige la barra anotada con las dos bolas"""
    H,W=F.shape[1:3];g=lambda f:(f[...,:3].mean(-1)*(f[...,3]/255.)+190*(1-f[...,3]/255.)).astype(np.float32);R=c['rb'];G=[g(f) for f in F];o=[];T={}
    b0=llave(c['bar'],c['ix'][0])
    disc=tubo(2*R+1,2*R+1,[(R,R)],R-1)
    for f,i,gg in zip(F,c['ix'],G):
        b=llave(c['bar'],i);er=[]
        for k in(0,6):
            x,y=b[k];s=9;x0,y0=int(round(x))-R-s,int(round(y))-R-s;z=gg[y0:y0+2*(R+s)+1,x0:x0+2*(R+s)+1]
            t=np.full((2*R+1,)*2,38,np.float32);r=cv2.matchTemplate(z,t,cv2.TM_SQDIFF,mask=disc);r=r+(np.hypot(*np.mgrid[-s:s+1,-s:s+1])**2*1500);_,_,l,_=cv2.minMaxLoc(r);er.append((l[0]-s+int(round(x))-x,l[1]-s+int(round(y))-y))
        er=np.array(er);er[0]*=i not in c.get('quieta',());w=np.linspace(0,1,7)[:,None];o.append(b+er[0]*(1-w)+er[1]*w)
    return np.array(o)
def gris(f,t=30):
    s=f[...,:3].astype(int);return (s.max(-1)-s.min(-1)<t)
def limpiar(F,c,B):
    H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W];o=[];ih=c['ix'].index(c['limpio']);S=F[ih];M=[]
    for f,b,i in zip(F,B,c['ix']):
        f=f.copy();m=tubo(H,W,b,[c['rb']+3,9,8.5,10,8.5,8,c['rb']+3])>.5
        # el conector y el gancho cuelgan del centro
        x,y=b[3];m|=(np.abs(X-x)<20)&(Y>y-12)&(Y<y+12);gn=tubo(H,W,[(x,y),(x,y+46)],8)>.5;m|=gn
        z=m&(gris(f)|(f[...,3]<200));z=cv2.morphologyEx(z.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)));z=(cv2.dilate(z,np.ones((5,5)))>0)&(cv2.dilate(m.astype(np.uint8),np.ones((5,5)))>0)|(gn&(Y>y+8))
        # hombro: la misma piel sin la bola
        y0,x0,x1=c['hom'][1],c['hom'][0],c['hom'][2]
        if b[0,1]<c['hom'][1]+25:
            a=slice(120,175);r=cv2.matchTemplate(cv2.copyMakeBorder(S[...,:3],4,4,4,4,cv2.BORDER_REPLICATE)[a.start:a.stop+8,205:300+8],f[a,205:300,:3],cv2.TM_SQDIFF);_,_,l,_=cv2.minMaxLoc(r);dx,dy=4-l[0],4-l[1];Sh=cv2.warpAffine(pre(S),np.float32([[1,0,dx],[0,1,dy]]),(W,H))
            zh=(z&(((Y<y0)&(X<x1)&(X>x0-20))|((Y<c['hom'][1]+4)&(X>300)&(X<350)&(b[3,1]<c['hom'][1])))).astype(np.float32);zh=cv2.GaussianBlur(cv2.dilate(zh,np.ones((7,7))),(0,0),1.)*(Y<c['hom'][1]+4);p=pre(f);p=p*(1-zh[...,None])+Sh*zh[...,None];f=des(p);z=z&(zh<.5)
        den=tubo(H,W,[(0,0)],1)>2
        M.append(z);o.append((f,z))
    return o

PIE=dict(m=dict(iz=[(196,640),(194,682),(205,700)],de=[(352,640),(364,660),(352,676)],entre=[(232,698),(300,672)]),h=dict(iz=[(196,640),(193,676),(204,697)],de=[(352,640),(362,652),(350,668)],entre=[(232,693),(300,664)]))
def base(q):
    c,F=prepara(q);H,W=F.shape[1:3];Y,X=np.mgrid[:H,:W];B=sigue(F,c);L=limpiar(F,c,B)
    # piernas y short: un solo cuadro, sin cable
    ib,ic=c['ix'].index(c['base']),c['ix'].index(c['cable']);p0,p1=pre(F[ib]),pre(F[ic]);t=tubo(H,W,llave(c['cab'],c['base']),6.5,1.)[...,None];t*=((Y<c['zap'])[...,None]);P0=p0*(1-t)
    d_=des(P0);tz=(tubo(H,W,llave(c['cab'],c['base']),5)>.5)&(Y>=c['zap'])&(d_[...,3]>60);d_=tapa(d_,tz,3);P0=pre(d_)
    o=[];cor=c['corte'];c=dict(c)
    for (f,z),b,i in zip(L,B,c['ix']):
        c['corte']=float(llave(cor,i));corte=np.clip((Y-c['corte'])/10,0,1).astype(np.float32)
        a=f[...,3]>200;piel=(~gris(f,26))|0;f0_=f.copy()
        # la barra sobre el vacío se borra; sobre el cuerpo se rellena
        cu=((~z)&a).astype(np.uint8);cu=cv2.morphologyEx(cu,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(25,25)));cu=cv2.erode(cu,np.ones((3,3)));
        E1,E2=llave(c['ei'],i),llave(c['ed'],i);u1=b[2]-E1;u1/=np.hypot(*u1);u2=b[4]-E2;u2/=np.hypot(*u2);si=np.maximum(tubo(H,W,[E1,b[2]-u1*20],llave(c['rai'],i)),tubo(H,W,[E2,b[4]-u2*18],llave(c['rad'],i)));cv2.fillPoly(si,[np.array(c['torso'],np.int32)],1.);cu=np.maximum(cu,(si>.5).astype(np.uint8));si=si>.5
        al=cv2.GaussianBlur((cu>0).astype(np.float32),(0,0),.8);f[...,3]=np.where(z,np.minimum(f[...,3],al*255),f[...,3])
        s=f[...,:3].astype(int);bl=(s.min(-1)>120)&gris(f,40)&(X>296)&(X<345)&(Y>235)&(Y<330);bl=cv2.dilate(bl.astype(np.uint8),np.ones((3,3)))>0
        ct=llave(c['cab'],i);ca=((tubo(H,W,ct,8)>.5)&gris(f,34))|(tubo(H,W,ct,3.6)>.5);ca&=(X>c['bx'])&(Y>b[3,1]+20);ca|=bl;ca=ca&(Y<c['corte']+12);n_=z|ca;f=np.dstack([tapa(f0_,n_&si|z,4)[...,:3],f[...,3]]);f[...,3]=np.where(ca&~si,0,np.where((n_)&si,255,f[...,3]))
        v=b[5]-b[4];v/=np.hypot(*v);l=(X-b[4][0])*v[0]+(Y-b[4][1])*v[1];f[...,3][(l>c['sale'][1]-1)&(np.abs((Y-b[4][1])*v[0]-(X-b[4][0])*v[1])<40)]=0
        s=f[...,:3].astype(int);hb=(s.min(-1)>165)&gris(f,45)&(X>205)&(X<245)&(Y>205)&(Y<250);f[...,3][cv2.dilate(hb.astype(np.uint8),np.ones((5,5)))>0]=0
        if i in c['osc']:
            tz=(tubo(H,W,[E1,b[2]-u1*c['osc'][i][1]],[27,14])>.5)&(Y<c['osc'][i][0])&(Y>c['osc'][i][2]);os_=((f[...,:3].max(-1)<118)|gris(f,34))&tz;os_=cv2.dilate(os_.astype(np.uint8),np.ones((5,5)))>0;g_=tapa(f,os_,4)[...,:3].astype(float);bu=tz&~os_&(f[...,3]>200)&~z;md=np.median(f[bu][:,:3],0);L=g_.mean(-1,keepdims=True);L=np.clip(L,0,md.mean()*1.12);w_=cv2.GaussianBlur(((os_|z)&tz&si).astype(np.float32),(0,0),2)[...,None]*.8;g_=g_*(1-w_)+(md/md.mean()*L)*w_;f=np.dstack([g_.clip(0,255).round().astype(np.uint8),f[...,3]]);f[...,3][os_&~si]=0
        # restos grises fuera del cuerpo
        fu=tubo(H,W,[b[4]-v*c['fu'][0],b[4]+v*c['fu'][0]],c['fu'][1])>.5;xe=np.interp(np.arange(H),[c['hom'][1]-20,c['hom'][1]+5,262,285,300,372],c['filo'])[:,None]
        re=(gris(f,30)|(f[...,3]<150))&(X>xe)&(Y>150)&(Y<c['corte']+15)&~fu&(f[...,3]>0);re|=(f[...,:3].max(-1)<118)&(X>329)&(Y>185)&(Y<c['corte'])&~(tubo(H,W,[b[4]],12.5)>.5)&(i>8)&(f[...,3]>0)
        if 'reloj' in c:
            w_=np.array([llave(c['reloj'],i)]);re|=(tubo(H,W,w_,14)>.5)&(gris(f,34)|(f[...,:3].max(-1)<95))&(f[...,3]>0)
            f[...,3][(tubo(H,W,w_,15)>.5)&~si&~fu]=0
        re=cv2.dilate(re.astype(np.uint8),np.ones((3,3)))>0;re&=(X>xe-4*('reloj' in c))&(Y>150)&~fu
        f=np.dstack([tapa(f,re&si,3)[...,:3],f[...,3]]);f[...,3][re&~si]=0
        a_=cv2.GaussianBlur(f[...,3].astype(np.float32),(0,0),1.3);bo=(cv2.dilate((re|ca|z).astype(np.uint8),np.ones((5,5)))>0);f[...,3]=np.where(bo,np.clip((a_-100)*255/90,0,255),f[...,3])
        n0,l0,st,_=cv2.connectedComponentsWithStats((f[...,3]>60).astype(np.uint8));k0=1+np.argmax(st[1:,4]);f[...,3][cv2.dilate((l0==k0).astype(np.uint8),np.ones((3,3)))==0]=0
        if i in c.get('borra',{}):f[...,3]=(f[...,3]*(1-pol(H,W,c['borra'][i],.8))).astype(np.uint8)
        p=pre(f)
        # abajo solo quedan antebrazo y mano
        m=np.zeros((H,W),np.float32)
        for k,A in(('i',2),('d',4)):
            co=llave(c['codo'+k],i);m=np.maximum(m,tubo(H,W,[co,b[A]],[24,27],3))
        pi=cv2.morphologyEx((~gris(f,24)&(f[...,3]>120)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)));pi=cv2.morphologyEx(pi,cv2.MORPH_OPEN,np.ones((3,3)));m=m*cv2.GaussianBlur(cv2.dilate(pi,np.ones((3,3))).astype(np.float32),(0,0),.8)
        m=m*(1-cv2.GaussianBlur(z.astype(np.float32),(0,0),.7)*(Y>c['corte']-4));w=np.maximum(1-corte,m)[...,None];o.append(p*w+P0*(1-w))
    return c,o,B
def banda(q,p,b,c,fa=0.):
    """p cuadro sin barra; b posiciones de la barra; pone la banda"""
    H,W=p.shape[:2];Y,X=np.mgrid[:H,:W];e=PIE[q];iz,de=b[2],b[4]
    # puño: piel cerca de la mano, por delante de la banda
    pi=np.clip((p[...,0]-p[...,2]-22)/14,0,1)*(p[...,3]/255);pi=cv2.morphologyEx(pi.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5)))
    u=(b[2]-b[1]);u/=np.hypot(*u);v=(b[5]-b[4]);v/=np.hypot(*v)
    pu=np.maximum(tubo(H,W,[iz-u*c['pu'][0],iz+u*c['pu'][0]],c['pu'][1],1.),tubo(H,W,[de-v*c['pu'][0],de+v*c['pu'][0]],c['pu'][1],1.))*pi
    pu=cv2.GaussianBlur(pu,(0,0),.6)[...,None]
    g_=5.4+.06*np.sin(fa)-1.0*np.clip((330-iz[1])/180,0,1);A=iz-u*c['sale'][0];D=de+v*c['sale'][1]
    piso=cinta(H,W,np.linspace(*e['entre'],12),3.2,3.0);atr=sobre(p,piso)
    lar=lambda s,L:cinta(H,W,curva([s]+L,60),4.6,4.2)
    # baja recta y se mete bajo la suela
    g=np.zeros((H,W,4),np.float32)
    for s,L,sg in((A,e['iz'],-1),(D,e['de'],1)):
        r=np.linspace(s,L[1],40);r=np.vstack([r,np.array(L[2])[None]]);t=np.linspace(0,1,40)
        z=cinta(H,W,r[:-1],g_,g_*.85);g=sobre(z,g)
    h=cinta(H,W,np.array([A,iz,b[3],de,D]) if 0 else np.linspace(A,D,40),g_+.6,g_+.6);g=sobre(h,g)
    f=sobre(g*(1-pu),atr);return f
def punos(p,P,B,y,c):
    """los puños viajan enteros entre dos cuadros: el intermedio los dejaba borrosos"""
    H,W=p.shape[:2];j=min(int(y),len(P)-2);t=y-j
    if t<.03 or t>.97:return p
    b=B[j]*(1-t)+B[j+1]*t;w=np.clip((t-.485)/.03,0,1);w=w*w*(3-2*w)
    for k in(2,4):
        S=np.zeros((H,W,4),np.float32)
        for q,v in((j,1-w),(j+1,w)):
            if v<=0:continue
            b0=B[q];u=b0[k+1]-b0[k-1] if k==4 else b0[k]-b0[k-1];u=u/np.hypot(*u);z=P[q];r=c['pu'][1]-1;m=tubo(H,W,[b0[k]-u*(c['pu'][0]-4),b0[k]+u*(c['pu'][0]-4)],r,1.6)
            pi=np.clip((z[...,0]-z[...,2]-22)/14,0,1)*(z[...,3]/255);pi=cv2.GaussianBlur(cv2.morphologyEx(pi.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5))),(0,0),.5);d=b[k]-b0[k]
            S+=v*cv2.warpAffine((z*(m*pi)[...,None]).astype(np.float32),np.float32([[1,0,d[0]],[0,1,d[1]]]),(W,H),flags=cv2.INTER_LINEAR)
        p=sobre(S,p)
    return p
def suelo_(P,c):
    """cuerpo sin antebrazos: torso con los brazos abajo + piernas con los brazos arriba"""
    H,W=P[0].shape[:2];Y,X=np.mgrid[:H,:W];y0=275
    t=pol(H,W,[c['torso']],1.2) if 0 else np.zeros((H,W),np.float32)
    m=np.zeros((H,W),np.uint8);T_=[(250,125),(335,125),(345,150),(343,198),(326,212),(318,235),(316,262),(321,290),(335,360),(205,360),(229,290),(232,262),(229,243),(222,222),(222,205),(240,160)] if c['q']=='m' else c['torso'];cv2.fillPoly(m,[np.array(T_,np.int32)],255,cv2.LINE_AA);m[:206]=255;m[206:214,228:]=255;t=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),.8);w=np.clip((Y-y0+8)/16,0,1)[...,None]
    return P[0]*t[...,None]*(1-w)+P[-1]*w
def limpia_brazos(P,B,c):
    H,W=P[0].shape[:2];Y,X=np.mgrid[:H,:W];o=[]
    for p,b,i in zip(P,B,c['ix']):
        f=des(p);s=f[...,:3].astype(int)
        for k,ek,rk in((4,'ed','rad'),(2,'ei','rai')):
            e=np.array(llave(c[ek],i));r=llave(c[rk],i);u=(b[k]-e)/np.hypot(*(b[k]-e));m=tubo(H,W,[e,b[k]-u*17],[r[0]-1,r[1]+1])>.5
            z=m&(f[...,3]>120)&((s.max(-1)<92)|(gris(f,36)&(s.max(-1)<185)));z=cv2.dilate(z.astype(np.uint8),np.ones((5,5)))>0;z&=m;f=tapa(f,z|(cv2.dilate(m.astype(np.uint8),np.ones((7,7)))>0)&~m&(gris(f,36)|(f[...,3]<200)),4) if z.any() else f;f[...,3][z]=np.maximum(f[...,3][z],0)
        z=(X>205)&(X<245)&(Y>198)&(Y<(262 if i<7 else 200))
        for k,ek,rk in((4,'ed','rad'),(2,'ei','rai')):
            e=np.array(llave(c[ek],i));r=llave(c[rk],i);u=(b[k]-e)/np.hypot(*(b[k]-e));z|=(tubo(H,W,[e+u*10,b[k]-u*17],[r[0]+5,r[1]+6])>.5)
        a=f[...,3].astype(np.float32);g=np.clip((cv2.GaussianBlur(a,(0,0),2.2)-85)/85,0,1)*255;w=cv2.GaussianBlur(z.astype(np.float32),(0,0),2);n=a*(1-w)+np.minimum(g,np.where(a>20,255,a))*w;f[...,3]=n.clip(0,255).astype(np.uint8)
        o.append(pre(f))
    return o
def rellena_h(P,B,c):
    """él: el brazo lejano sale del cuadro original (limpio) y solo se rellena lo que tapaba el gancho"""
    H,W=P[0].shape[:2];Y,X=np.mgrid[:H,:W];o=[];F=carga(c['src'],c['ix'])
    for p,b,i,f0 in zip(P,B,c['ix'],F):
        if i<11:o.append(p);continue
        e=np.array(llave(c['ed'],i));u=(b[4]-e)/np.hypot(*(b[4]-e));s=f0[...,:3].astype(int)
        reg=(np.maximum(tubo(H,W,[(330,175),(328,215),e],[19,20,24]),tubo(H,W,[e,b[4]-u*13],[24,17]))>.5)&(Y>176)&(X>312)
        sk=(((s[...,0]-s[...,2])>np.maximum(26,s[...,0]*.27))&(f0[...,3]>200)&reg).astype(np.uint8);sk=cv2.morphologyEx(sk,cv2.MORPH_OPEN,np.ones((3,3)))
        n,l,st,_=cv2.connectedComponentsWithStats(sk);sk=np.isin(l,1+np.where(st[1:,4]>60)[0]).astype(np.uint8)
        U=np.maximum(tubo(H,W,[(326,185),(326,215),e-(4,0)],[9,10,12]),tubo(H,W,[e,b[4]-u*17],[13,9]))>.5
        ce=cv2.morphologyEx(sk,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(9,9)))|(U&(X>314)).astype(np.uint8);ce=cv2.morphologyEx(ce,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(7,7)));ho=(ce>0)&(cv2.erode(sk,np.ones((3,3)))==0)&(cv2.erode(ce,np.ones((3,3)))>0)|((ce>0)&(sk==0));ho=(cv2.dilate(ho.astype(np.uint8),np.ones((3,3)))>0)&(ce>0)
        af=(cv2.dilate(ce,np.ones((11,11)))>0)&(ce==0);g=tapa(f0,ho|af,4)[...,:3].astype(np.float32);g=np.where(ho[...,None],cv2.GaussianBlur(g,(0,0),1.2),g)
        w=cv2.GaussianBlur(ce.astype(np.float32),(0,0),.9);w=np.clip((w-.25)/.6,0,1)[...,None]
        # lo viejo del brazo se va; queda camiseta o vacío
        vi=cv2.GaussianBlur((reg&(X>(318 if i<20 else 322))).astype(np.float32),(0,0),1.)[...,None]*np.clip((Y-(180 if i>20 else 205))/6,0,1)[...,None]
        L=np.dstack([g,np.full((H,W),255.,np.float32)])*w;q=L+p*(1-vi)*(1-w);z=pol(H,W,[[(303,224),(320,230),(320,248),(301,254)]] if i==11 else [[(288,157),(300,157),(300,170),(283,170)]] if i>20 else [[(0,0),(1,0),(1,1)]],.8)[...,None];o.append(q*(1-z)+P[0]*z)
    return o
def antebrazos(p,P,B,y,c,S):
    """antebrazo y puño viajan enteros, girando sobre el codo; RIFE solo mueve el resto"""
    H,W=p.shape[:2];Y,X=np.mgrid[:H,:W];j=min(int(y),len(P)-2);t=y-j;ix=c['ix'];to=np.zeros((H,W),np.uint8);cv2.fillPoly(to,[np.array(c['torso'],np.int32)],255);to=cv2.erode(to,np.ones((7,7)));to[:,:240]=0;to[:,(400 if c['q']=='m' else 308):]=0;to=cv2.GaussianBlur(to.astype(np.float32)/255*np.clip((Y-203)/8,0,1)*np.clip((345-Y)/15,0,1),(0,0),1.5)[...,None];p=p*(1-to)+S*to;b=B[j]*(1-t)+B[j+1]*t;w=float(np.clip((t-.4)/.2,0,1)) if c['q']=='m' else float(np.clip((t-.47)/.06,0,1));w=w*w*(3-2*w)
    for k,ek,rk,hx in((4,'ed','rad',333),(2,'ei','rai',207)):
        e=[np.array(llave(c[ek],ix[q])) for q in(j,j+1)];h=[B[q][k] for q in(j,j+1)];r=[np.array(llave(c[rk],ix[q]))+1 for q in(j,j+1)]
        E=e[0]*(1-t)+e[1]*t;pr=lambda s:h[0]*(1-s)+h[1]*s
        # giro con largo interpolado
        a=[np.arctan2(*(h[q]-e[q])[::-1]) for q in(0,1)];l=[np.hypot(*(h[q]-e[q])) for q in(0,1)];h_=E+(l[0]*(1-t)+l[1]*t)*np.array([np.cos(a[0]*(1-t)+a[1]*t),np.sin(a[0]*(1-t)+a[1]*t)])
        z=np.zeros((H,W),np.float32)
        for s_ in np.linspace(-.08,1.08,6):
            g=pr(s_);u=(g-E)/np.hypot(*(g-E));z=np.maximum(z,tubo(H,W,[E+u*6,g+u*5],[r[0][0]+7,max(r[0][1],16)+7]))
        z=z*(1-tubo(H,W,[(hx,150),E],[27,r[0][0]+.5] if k==2 else [15,r[0][0]+.5]));z=cv2.GaussianBlur(z,(0,0),1.)[...,None];p=p*(1-z)+S*z
        A=np.zeros((H,W,4),np.float32)
        for q,v in((0,1-w),(1,w)):
            if v<=0:continue
            Q=P[j+q];u=(h[q]-e[q])/l[q];m=tubo(H,W,[e[q],h[q]-u*14,h[q]],[r[q][0]+1.5,r[q][1]+1,15.5],.8);m=np.maximum(m,tubo(H,W,[h[q]+u*3],14.5,.8))
            pi=np.clip((Q[...,0]-Q[...,2]-20)/14,0,1)*(Q[...,3]/255);pi=cv2.morphologyEx(pi.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5)));L=Q*(m*pi)[...,None]
            t0=np.arctan2(*(h_-E)[::-1]);d=t0-a[q];s=np.hypot(*(h_-E))/l[q];R=np.array([[np.cos(d),-np.sin(d)],[np.sin(d),np.cos(d)]])@(np.eye(2)+(s-1)*np.outer(u,u));M=np.c_[R,E-R@e[q]].astype(np.float32)
            A+=v*np.clip(cv2.warpAffine(L,M,(W,H),flags=cv2.INTER_CUBIC),0,255)
        A[...,:3]=np.minimum(A[...,:3],A[...,3:]);p=sobre(A,p);c['_m'][k]=h_
    return p
def tiempo(i,n):return vuelta(i,n)
def rojo(q,p,b,c,x):
    H,W=p.shape[:2];m=pol(H,W,c['mus'],3)*cv2.GaussianBlur((p[...,0]-p[...,2]>28).astype(np.float32),(0,0),1.);ya=np.clip((p[...,0]-p[...,1]-np.maximum(38,p[...,0]*.36))/28,0,1);t=encender(p/255.,[(m*(1-.8*ya),fibras((H,W),80),.85)],np.clip(.42-.42*x*2.2,0,1));return (t*255).astype(np.float32)
K['h'].update(fu=(9,12),filo=[345,320,315,313,316,332],zap=652,torso=[(240,130),(345,130),(345,222),(320,240),(313,262),(312,285),(315,300),(331,372),(200,372),(215,250),(240,200)],ei={0:(203,262),8:(203,252),11:(203,258),24:(203,250)},ed={0:(328,262),8:(334,256),11:(332,257),14:(334,254),24:(338,245)},rai={0:[23,12],24:[23,12]},rad={0:[17,11],24:[17,11]},corte={0:285,24:285},bx=300,codoi={0:(205,255),8:(195,250),11:(200,255),24:(200,255)},codod={0:(328,255),8:(330,255),11:(335,265),24:(340,255)},pu=(13,17),sale=(17,17),mus=[[(216,195),(228,200),(226,235),(212,250),(206,238),(212,218)],[(316,205),(328,203),(332,225),(330,244),(318,248),(313,228)]])
def mueve(b,c):
    b=np.array(b);d=c['_m'][2]-b[2];e=c['_m'][4]-b[4];w=np.array([0,0,0,.5,1,1,1])[:,None];return b+d*(1-w)+e*w
def todo(q):
    c,P,B=base(q);P=limpia_brazos(P,B,c) if q=='m' else rellena_h(P,B,c);c['q']=q;n=108;D=np.array([sum(np.hypot(*(B[j+1][k]-B[j][k])) for k in (2,4))/2 for j in range(len(P)-1)]);D=D+.12*D.mean();print(D.round(1));S=Paso(P,54,par=np.r_[0,np.cumsum(D)]);S.Q=4000;PS=pasos(n);SU=suelo_(P,c);o=[]
    for i in range(n):
        x=PS[i];p,y=S(x);c['_m']={};b=llave({k:B[k] for k in range(len(B))},y)
        if q=='m' or 4.02<y<4.98:p=antebrazos(p,P,B,y,c,SU);b=mueve(b,c)
        else:p=punos(p,P,B,y,c)
        p=rojo(q,p,b,c,x);o.append(des(banda(q,p,b,c,i*.7)))
    o=[orilla.orilla(f) for f in o];guardar(np.stack(o),[42,42,41]*(n//3),'rA/'+c['sal']+('-mujer' if q=='m' else '')+'.webp',90)
if __name__=='__main__':
    q=sys.argv[1]
    if len(sys.argv)>2 and sys.argv[2]=='medio':
        c,P,B=base(q);P=limpia_brazos(P,B,c) if q=='m' else rellena_h(P,B,c);c['q']=q;SU=suelo_(P,c);n=len(P)-1;G=[]
        for y in np.linspace(0,n,24):
            j=min(int(y),n-1);t=y-j;f=P[j] if t<.5 else P[j+1];c['_m']={};p=antebrazos(f,P,B,y,c,SU);b=mueve(B[j]*(1-t)+B[j+1]*t,c);G.append(des(banda(q,rojo(q,p,b,c,y/n),b,c)))
        ver(G,'va1/m.jpg',6,2.1,0,caja=(160,100,420,370),fondo=(205,205,205));sys.exit()
    if len(sys.argv)>2:
        c,P,B=base(q);P=limpia_brazos(P,B,c) if q=='m' else rellena_h(P,B,c);c['q']=q;n=len(P);J=eval(sys.argv[3]) if len(sys.argv)>3 else range(0,len(P),2);ca=eval(sys.argv[4]) if len(sys.argv)>4 else None;ver([des(banda(q,rojo(q,P[j],B[j],c,j/n),B[j],c)) for j in J],'va1/b.jpg',4,3.2 if ca else 1.1,20 if ca else 0,caja=ca)
    else:todo(q)
