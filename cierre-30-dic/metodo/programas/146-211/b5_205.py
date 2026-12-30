"""205 libro abierto, VISTA DESDE ARRIBA sobre colchoneta: acostado de lado, rodillas dobladas y juntas, brazos al frente
(pantalla arriba); el brazo de arriba se abre hasta el otro lado. Figura base: dead-bug, cuadro 0.  python3 b5_205.py h|m [foto]"""
import sys
from b5_com import *
from pose import ciclo
from b5_rojo import limpia

C={'h':dict(s='dead-bug',suf='',J=(406,412),punta=(393,197),mun=(388,262),r=23,
      brazo=[(390,196),(396,199),(399,208),(399,225),(400.5,240),(398.5,252),(399.5,262),(401.5,275),(404.5,290),(408.5,302),(411,312),(412,325),(412,340),(413,352),(414,365),(415.5,374),(419.5,388),(423,398),(424,410),(406,414),(392,408),(388,396),(384,381),(381.5,360),(380.6,340),(380.4,320),(380.4,300),(381.4,280),(382.4,265),(381,255),(383.4,245),(382,235),(384,222),(387,207)],
      Lmax=150,abd=[(285,382),(345,374),(372,392),(380,416),(372,446),(300,462),(280,440)],piel=(384,300,402,370),
      rojos=[[(344,403),(358,393),(375,396),(381,408),(372,418),(354,418)],[(346,432),(366,427),(386,431),(398,440),(386,448),(362,448),(348,443)]]),
   'm':dict(s='dead-bug-mujer',suf='-mujer',J=(383,418),punta=(393,196),mun=(390,270),r=18,
      brazo=[(393,196),(397,203),(398.5,220),(399.5,233),(398,250),(401,258),(401.5,268),(397.5,273),(397.5,300),(397.5,325),(394,345),(392,360),(393,380),(396,392),(397.5,405),(398,420),(383,424),(369,419),(368,400),(369,385),(369,365),(370,345),(371,330),(372,315),(374,300),(377,285),(380,272),(382.5,268),(381.5,260),(384.5,255),(383,240),(384,225),(387,209),(390,198)],
      Lmax=150,abd=[(262,378),(318,370),(322,452),(264,450)],piel=(375,300,392,360),
      rojos=[[(350,424),(364,415),(380,420),(388,432),(382,442),(364,444),(349,436)]])}

def mascara_redonda(x0,y0,x1,y1,r,s=4):
    z=np.zeros((H*s,W*s),np.uint8)
    cv2.rectangle(z,(int((x0+r)*s),int(y0*s)),(int((x1-r)*s),int(y1*s)),255,-1);cv2.rectangle(z,(int(x0*s),int((y0+r)*s)),(int(x1*s),int((y1-r)*s)),255,-1)
    for cx,cy in ((x0+r,y0+r),(x1-r,y0+r),(x0+r,y1-r),(x1-r,y1-r)):cv2.circle(z,(int(cx*s),int(cy*s)),int(r*s),255,-1)
    return cv2.resize(z,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
def colchoneta(dy):
    y0,y1=232+dy,540+dy
    m=mascara_redonda(16,y0,544,y1,28)
    col=np.array([86,90,97.],np.float32)*(1.07-.14*((Y-y0)/(y1-y0)).clip(0,1))[...,None]
    linea=np.clip(mascara_redonda(26,y0+10,534,y1-10,20)-mascara_redonda(27.6,y0+11.6,532.4,y1-11.6,19),0,1)[...,None]
    col=col*(1-linea)+np.array([134,139,147.],np.float32)*linea
    o=np.dstack([col*m[...,None],255*m]).astype(np.float32)
    so=cv2.GaussianBlur(mov(np.dstack([m*0,m*0,m*0,m*110]).astype(np.float32),(3,6)),(0,0),5)
    return sobre(o,so),m

def prepara(q):
    c=C[q];f=carga(c['s'],0)
    a=f[...,3].astype(np.float32);op=cv2.dilate((a>225).astype(np.uint8),np.ones((5,5)))
    a[(op==0)&(Y>415)]=0;a[(Y>428)&((X>398)|(X<200))&(a<215)]=0;f[...,3]=a.astype(np.uint8)   # sombra de piso fuera
    if q=='m':
        quita_logo(f,(318,414,342,440),75);quita_logo(f,(252,398,276,422),75)
    f=limpia(f,c['abd'],c['piel'])
    lab=cv2.cvtColor(f[...,:3],cv2.COLOR_RGB2LAB).astype(np.float32);z=poli(c['abd'],3)
    L=lab[...,0];suave_=cv2.GaussianBlur(L,(0,0),5)                  # quitar las líneas blancas que deja el rojo
    Ln=np.where(L>suave_,suave_+(L-suave_)*.2,L);lab[...,0]=L*(1-z)+np.minimum(Ln,c['Lmax']+(Ln-c['Lmax']).clip(0)*.3)*z
    f[...,:3]=cv2.cvtColor(lab.clip(0,255).astype(np.uint8),cv2.COLOR_LAB2RGB)
    rgb=f[...,:3].astype(np.float32);zz=poli(c['abd'],1.5)
    zz=np.maximum(zz,cv2.dilate(zz,np.ones((9,9))))
    g=rgb@np.array([.3,.59,.11],np.float32)
    tela=((np.maximum(rgb[...,1],rgb[...,2])<62)&(rgb[...,0]-rgb[...,1]>7)).astype(np.float32)
    w=cv2.GaussianBlur(cv2.dilate(tela,np.ones((3,3))),(0,0),.8)*zz
    negro=np.dstack([np.minimum(rgb[...,1],40)+1]*3)
    if q=='h':rgb=rgb*(1-w[...,None])+negro*w[...,None]
    piel_=cv2.GaussianBlur(((g>75)&(rgb[...,0]-rgb[...,2]>20)).astype(np.float32),(0,0),1.2)*poli(c['abd'],3)
    liso=cv2.bilateralFilter(rgb.astype(np.float32),9,28,5)
    rgb=rgb*(1-piel_[...,None])+liso*piel_[...,None]
    if q=='m':   # bordes limpios del abdomen: fuera de la piel, la ropa queda negra
        piel_m=poli([(277.5,370),(290,372),(304,369),(315,367),(315.5,385),(317,400),(315.5,420),(317,455),(278.5,455),(279,420),(278,400)],.7)
        g=rgb@np.array([.3,.59,.11],np.float32)
        negro=np.dstack([np.minimum(g*.45,34)]*2+[np.minimum(g*.45,34)+1])
        zm=(poli([(262,378),(318,370),(322,452),(264,450)],.7)*(1-piel_m))[...,None]
        rgb=rgb*(1-zm)+negro*zm
    f[...,:3]=rgb.clip(0,255).astype(np.uint8)
    p=pre(f)
    J=np.array(c['J'],float)
    mb=poli(c['brazo'],.6,[(J[0],J[1],c['r']-5)])
    disco=poli([],.8,[(J[0],J[1],c['r'])])
    cuerpo=p*(1-np.clip(poli(c['brazo'],.6)*(1-disco),0,1))[...,None]
    br=p*(mb*np.clip((J[1]+9-Y)/19,0,1))[...,None]       # el arranque del brazo se difumina sobre el hombro fijo
    d=des(cuerpo);x0,y0,x1,y1=int(J[0])-34,int(J[1])-30,int(J[0])+14,int(J[1])+22     # pliegue oscuro de la axila
    z=d[y0:y1,x0:x1];osc=((z[...,:3]@np.array([.3,.59,.11])<78)&(z[...,3]>200)).astype(np.uint8)
    osc=cv2.dilate(osc,np.ones((3,3)));lleno=cv2.inpaint(z[...,:3].copy(),osc,6,cv2.INPAINT_TELEA)
    w=cv2.GaussianBlur(osc.astype(np.float32),(0,0),1.4)[...,None]*.8;z[...,:3]=(z[...,:3]*(1-w)+lleno*w).astype(np.uint8)
    if q=='h':cuerpo=pre(d).astype(np.float32)
    wy=c['mun'][1]
    mano=br*np.clip((wy+2-Y)/3,0,1)[...,None];resto=br*np.clip((Y-(wy-3))/3,0,1)[...,None]
    fib=musculo.fibras((H,W),8,5,1.6,24)
    return c,dict(cuerpo=cuerpo,mano=mano,resto=resto,fib=fib)

def brazo(c,k,phi):
    J=np.array(c['J'],float);u=np.array(c['punta'],float)-J;u/=np.linalg.norm(u);n=np.array((-u[1],u[0]))
    f=np.radians(phi);a=.48
    th=np.arctan2(a*np.sin(f),np.cos(f));s=np.hypot(a*np.sin(f),np.cos(f));w=1+.07*np.sin(f)
    R=np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]])
    A=R@(s*np.outer(u,u)+w*np.outer(n,n))
    ar=warp(k['resto'],np.c_[A,J-A@J])
    Wp=np.array(c['mun'],float);W2=J+A@(Wp-J);B=R*w
    ma=warp(k['mano'],np.c_[B,W2-B@Wp])
    return junta(ar,ma)

def sombra(alfa,d,blur,fz):
    z=np.dstack([alfa*0,alfa*0,alfa*0,alfa*fz]).astype(np.float32)
    return cv2.GaussianBlur(mov(z,d),(0,0),blur)

def cuadro(c,k,phi,v,br,dy=-24):
    cuerpo=k['cuerpo']
    for i,P in enumerate(c['rojos']):
        cuerpo=enciende(cuerpo,poli(P,3.2),k['fib'],v,.9)
    h=float(np.sin(np.radians(phi)))
    arr=brazo(c,k,phi)
    if c['suf']:
        lejos=mov(brazo(c,k,0),(-9,1))*np.array((.74,.71,.71,1.),np.float32)    # brazo de abajo: queda al frente
        fig=junta(lejos,cuerpo)
    else:fig=cuerpo
    so=cv2.GaussianBlur(mov(arr,(5+12*h,7+14*h))[...,3],(0,0),3+6*h)/255*(.34-.12*h)
    fig=fig.copy();fig[...,:3]*=(1-so*(fig[...,3]/255))[...,None]
    o=junta(fig,arr)
    o=mov(o,(0,dy-br*.55))
    o=o.copy();o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    r=fin(o)
    mat,m=colchoneta(dy)
    e=1.08;G=[[e,0,(1-e)*278],[0,e,(1-e)*382]]          # figura un poco más grande para el celular
    s1=sombra(warp(mov(cuerpo,(0,dy)),G)[...,3],(8,11),6,.42)
    s2=sombra(warp(mov(arr,(0,dy)),G)[...,3],(8+34*h,11+38*h),4+9*h,.42-.16*h)
    for s in (s1,s2):mat=mat.copy();mat[...,:3]*=(1-s[...,3]/255*m)[...,None]
    fg=warp(pre(r).astype(np.float32),G);fg[...,:3]=np.minimum(fg[...,:3],fg[...,3:])
    z=junta(mat,fg)
    return des(z)

def go(q,foto=False):
    c,k=prepara(q);n=120
    if foto:
        L=[cuadro(c,k,p,.35+.6*p/176,0) for p in (0,45,90,135,176)]
        vista(L,f'v/b5_205{q}.jpg',5);return
    import os,time,hashlib;t0=time.time();ver=hashlib.md5(open(__file__,'rb').read()).hexdigest()[:8];rutas=[]
    for i in range(n):
        ruta=f'/tmp/b5_205{q}_{ver}_{i}.npy';rutas.append(ruta)
        if os.path.exists(ruta):continue
        if time.time()-t0>40:print('falta, correr otra vez',i);return
        u=float(ciclo(i,n,(0,0),(.09,0),(.45,1),(.64,1),(.95,0)))
        resp=np.sin(2*np.pi*3*i/n)
        phi=172*u+2.2*resp*u+.6*np.sin(2*np.pi*4*i/n)*(1-u)
        np.save(ruta,cuadro(c,k,phi,float(min(1,.36+.6*u+.03*resp)),resp))
    salva([np.load(r) for r in rutas],'libro-abierto'+c['suf'])
if __name__=='__main__':go(sys.argv[1],len(sys.argv)>2)
