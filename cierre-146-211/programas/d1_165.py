"""165 mujer: top entero (copa unida a las tiras) y hombro de atras con contorno continuo, sobre la placa del torso.
python3 c1_165.py foto j... | todo"""
import sys;A=sys.argv[1:];sys.argv=['x','no']
_src=open('/home/user/w/b1_165.py').read().split("if __name__=='__main__':")[0]
_v='lej=lej*np.clip(((X-S_F[0])*uf[0]+(Y-S_F[1])*uf[1]+16)/22,0,1)[...,None]'
assert _v in _src
_w='z=sobre(af,lej)'
assert _w in _src
exec(_src.replace(_v,'lej=lej*hombro(uf)[...,None]').replace(_w,'z=junta(sobre(af,lej),EF)'))
def junta(z,E):
    # redondea el codo lejano: cierra la muesca, quita la punta y rellena con la piel de al lado
    x0,y0=int(E[0])-42,int(E[1])-42;c=z[y0:y0+84,x0:x0+84].astype(np.float32);a=c[...,3]
    k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
    m=cv2.morphologyEx((a>115).astype(np.uint8),cv2.MORPH_CLOSE,k(17));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,k(9))
    obj=cv2.GaussianBlur(m.astype(np.float32),(0,0),.8)*255
    yy,xx=np.mgrid[y0:y0+84,x0:x0+84];w=np.clip((31-np.hypot(xx-E[0],yy-E[1]))/5,0,1).astype(np.float32)
    na=a*(1-w)+obj*w
    rgb=np.clip(c[...,:3]*255/np.maximum(a,1)[...,None],0,255).astype(np.uint8)
    falta=((a<225)&(na>8)&(w>0)).astype(np.uint8)
    if falta.any():
        r2=cv2.inpaint(rgb,cv2.dilate((a<225).astype(np.uint8),k(3)),5,cv2.INPAINT_TELEA);rgb=np.where(falta[...,None]>0,r2,rgb)
    z=z.copy();z[y0:y0+84,x0:x0+84]=np.dstack([rgb*(na/255)[...,None],na]);return z
def hombro(u):
    # hombro lejano con borde redondo y firme (sin difuminado que se vea fuera del torso)
    P=(X-S_F[0])*u[0]+(Y-S_F[1])*u[1];Q=np.abs((Y-S_F[1])*u[0]-(X-S_F[0])*u[1])
    s=np.clip((P+2)/18,0,1);s=s*s*(3-2*s)
    k=np.where(P>=16,1.,np.clip(11+17*s-Q+.5,0,1)*np.clip(P+6.5,0,1))
    return np.maximum(k,D['t'][...,3]/255).astype(np.float32)
from a1_base import guardar
def pr(P):return [((x-4)/.93,(y-30)/.93) for x,y in P]            # coords finales -> placa
D=piezas();t=D['t'].astype(np.float32)
def curva_(P,n=8):
    P=np.array(P,float);o=[]
    for i in range(len(P)-1):
        p0,p1,p2,p3=P[max(i-1,0)],P[i],P[i+1],P[min(i+2,len(P)-1)]
        for s in np.linspace(0,1,n,endpoint=False):
            o.append(.5*(2*p1+(-p0+p2)*s+(2*p0-5*p1+4*p2-p3)*s*s+(-p0+3*p1-3*p2+p3)*s**3))
    o.append(P[-1]);return [tuple(v) for v in o]
# 1) hombro lejano: contorno redondo; lo que sobresale fuera se va y las muescas se rellenan de piel
borde=curva_([(350,357),(358,355),(366,352),(374,351),(382,354),(390,361),(394,371),(397,384),(401,391),(407,396)])
fuera=poli(pr([(350,325),(412,325),(412,396),(407.5,396)]+borde[::-1]),.6)
dentro=poli(pr(borde[:-22]+[(392,376),(352,376)]),.6)
d=np.round(des(t)).astype(np.uint8);falta=((dentro>.5)&(d[...,3]<235)).astype(np.uint8)
rgb=cv2.inpaint(d[...,:3].copy(),cv2.dilate(falta,np.ones((3,3),np.uint8)),5,cv2.INPAINT_TELEA)
al=d[...,3].astype(np.float32);al=np.maximum(al,np.where(falta>0,dentro*255,0))*(1-fuera)
t=pre(np.dstack([np.where(falta[...,None]>0,rgb,d[...,:3]),al]).astype(np.uint8)).astype(np.float32)
# 2) el top: una sola prenda, de la banda a la tira cercana y con el escote hasta la tira lejana
arriba=curva_([(247,353),(256,347),(266,343.5),(279,342),(291,344),(302,349),(312,354),(322,356.5),(333,356)])
abajo=curva_([(340,361),(333,365.5),(324,371),(313,379),(300,385),(284,386),(270,389),(258,396),(247,388),(244,370),(247,353)])
cop=poli(pr(arriba+abajo),.7)
escote=poli(pr(curva_([(326,355),(336,353.5),(345,353),(355,355.5)])+curva_([(357,361),(346,359),(336,360),(328,363)])),.6)
m=np.maximum(cop,escote)
def fin_(x,y):return ((x-4)/.93,(y-30)/.93)
def brillo(c,rx,ry,g):
    cx,cy=fin_(*c);return g*np.exp(-((X-cx)/(rx/.93))**2-((Y-cy)/(ry/.93))**2)
L=(27+brillo((283,352),22,7,17)+brillo((262,362),9,18,8)+brillo((318,366),10,6,7)-brillo((300,381),26,7,7)).astype(np.float32)
rng=np.random.default_rng(7);L=L+cv2.GaussianBlur(rng.standard_normal((H,W)).astype(np.float32),(0,0),.8)*2.2
col=np.dstack([L*1.02,L*.99,L*1.01]).clip(0,255)
t=sobre(np.dstack([col*m[...,None],m*255]).astype(np.float32),t)
# costura bajo el pecho, como la de la banda
cost=poli(pr(curva_([(262,372),(276,377),(292,376),(306,370),(318,361)])+curva_([(318,362.4),(306,371.6),(292,377.6),(276,378.6),(262,373.6)])),.5)*.55
t=t*(1-cost[...,None])+np.dstack([np.full((H,W,3),56.,np.float32)*(t[...,3:]/255),t[...,3]])*cost[...,None]
linea=curva_([(300,348),(312,354),(322,355.6),(334,354.2),(345,353.2),(354,355)])
sup=poli(pr(linea+[(354,320),(300,320)]),.6)
t=t*(1-sup)[...,None]
D['t']=t.astype(np.float32)
# d1: pico negro junto a la axila cercana -> piel del costado, con el borde de abajo seguido
def _liso(P):return curva_(P+[P[0]],10)
_pz=poli(pr([(250,406),(257,402),(262,402),(268,411),(273,419),(275,427),(274,433),(267,435),(260,430),(254,422),(248,414),(247,409)]),.9)
_t=D['t'].astype(np.float32)
_src=cv2.warpAffine(_t,np.float32([[1,0,-23],[0,1,-2]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255)
def _fx(q):return np.array(q,float)
_a,_b=_fx(pr([(246,411)]))[0],_fx(pr([(264,433)]))[0];_u=(_b-_a)/np.linalg.norm(_b-_a)
_dist=-(-(X-_a[0])*_u[1]+(Y-_a[1])*_u[0])          # distancia hacia adentro desde el borde de abajo
_so=np.clip(.62+.38*np.clip(_dist/9,0,1),0,1)[...,None]
_src=np.dstack([_src[...,:3]*_so,_src[...,3]])
D['t']=(_t*(1-_pz[...,None])+_src*_pz[...,None]).astype(np.float32)
from scipy.interpolate import PchipInterpolator
_R=PchipInterpolator([336,346,354,362,369,376,383,390],[398.3,399.4,401,401.8,400.6,398.4,397,398.6])
def hombro_liso(q):
    from scipy.ndimage import median_filter,gaussian_filter1d
    q=q.copy();a=q[...,3].astype(np.float32)
    def xr(y):
        k=np.where(a[y,340:432]>128)[0]
        if not len(k):return 0.
        i=340+int(k[-1]);return i+float(np.clip((a[y,i]-128)/255+(a[y,i+1]/255),0,1))
    w=np.clip((xr(346)-389)/8,0,1)*np.clip((xr(354)-393)/5,0,1)
    y0=336 if xr(336)>360 else 358
    ys=np.arange(y0,388);X0=np.array([xr(y) for y in ys])
    T=_R(ys);m=np.clip((ys-340)/6,0,1)*np.clip((388-ys)/4,0,1)
    B=X0+w*m*(T-X0);B=np.where(ys>=342,np.minimum(B,T+(1-m)*6),B)
    B=gaussian_filter1d(median_filter(B,9,mode='nearest'),2.2,mode='nearest')
    r=np.clip((ys-y0)/4,0,1)*np.clip((387-ys)/4,0,1);B=X0+(B-X0)*r
    for y,xa,xb,k in zip(ys,X0,B,r):
        if xa<=0 or k<=0:continue
        x=np.arange(372,432);al=a[y,372:432]
        nue=np.clip(xb+.5-x,0,1)*255
        zona=x>min(xa,xb)-4
        al2=np.where(zona,nue,al)
        pinta=zona&(nue>0)&(x>min(xa,xb)-3.5)
        i=np.where(pinta)[0]
        if len(i):
            src=q[y,372+i-5,:3].astype(np.float32);old_=q[y,372+i,:3].astype(np.float32)
            t_=np.clip((x[i]-(min(xa,xb)-3.5))/2,0,1)[:,None]*k
            q[y,372+i,:3]=np.round(old_*(1-t_)+src*t_).astype(np.uint8)
        q[y,372:432,3]=np.round(al2*k+al*(1-k)).astype(np.uint8)
    return q

_esc=open('/home/user/w/b1_165.py').read()
_esc=_esc[_esc.index('def escena(f,lv):'):_esc.index('M_=np.float32')]
_esc=_esc.replace(_v,'lej=lej*hombro(uf)[...,None]').replace(_w,'z=junta(sobre(af,lej),EF)')
_o="z=sobre(D['t'],z)                    # torso delante"
assert _o in _esc
_esc=_esc.replace(_o,_o+"\n    z=tapa_casquete(z,lej,EF)")
def tapa_casquete(z,lej,EF):
    v=EF-S_F;ang=np.degrees(np.arctan2(v[0],-v[1]));w=np.clip((ang+75)/40,0,1);w=w*w*(3-2*w)
    if w<=0:return z
    u=v/np.linalg.norm(v);s_=(X-S_F[0])*u[0]+(Y-S_F[1])*u[1];q=-(X-S_F[0])*u[1]+(Y-S_F[1])*u[0]
    m=np.clip((s_-2-(1-w)*40)/17,0,1);m=m*m*(3-2*m)*np.clip((48-s_)/8,0,1)
    rgb=lej[...,:3]/np.maximum(lej[...,3:]/255.,1e-3)
    piel=cv2.GaussianBlur(((rgb[...,0]-rgb[...,2]>30)&(rgb[...,0]>80)&(lej[...,3]>225)).astype(np.float32),(0,0),1.3)
    m=(m*piel*min(1.,3*w)).astype(np.float32)[...,None]
    return (z*(1-m)+lej*m).astype(np.float32)
exec(_esc)
# restos negros del top en los dos filos de la pieza del brazo cercano: piel del mismo brazo
def _sin_negro(p):
    u=des(p.astype(np.float32)).astype(np.float32);osc=((u[...,:3].max(-1)<92)&(u[...,3]>10)&(Y>340)&(Y<400)).astype(np.uint8)
    osc=cv2.dilate(osc,np.ones((3,3),np.uint8))>0
    for lado,dx in ((X<320,7),(X>=320,-7)):
        src=cv2.warpAffine(u,np.float32([[1,0,-dx],[0,1,0]]),(W,H),flags=cv2.INTER_LINEAR)
        k=osc&lado
        u[...,:3]=np.where(k[...,None],src[...,:3],u[...,:3])
    z_=cv2.dilate(osc.astype(np.uint8),np.ones((3,3),np.uint8))>0
    b_=cv2.GaussianBlur(u[...,:3]*(u[...,3:]/255),(0,0),2)/np.maximum(cv2.GaussianBlur(u[...,3]/255,(0,0),2),.02)[...,None]
    u[...,:3]=np.where(z_[...,None],b_,u[...,:3])
    return pre(np.round(u).clip(0,255).astype(np.uint8)).astype(np.float32)
D['un']=_sin_negro(D['un'])
def momento(j):
    n=108;r=recorrido(n,.41,.08,.46)
    return hombro_liso(sale(escena(float(1-r[j]),.36+.62*float(r[j])+.03*np.sin(j*1.3))))
if A[0]=='foto':
    G=[]
    for v in A[1:]:
        q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(momento(int(v))));G.append(q.convert('RGB').crop((180,300,430,480)).resize((1000,720),Image.BICUBIC))
    n=min(2,len(G));S=Image.new('RGB',(1006*n,726*((len(G)+n-1)//n)),(255,0,255))
    for i,g in enumerate(G):S.paste(g,(1006*(i%n),726*(i//n)))
    S.save('v/d1_165_foto.jpg',quality=93)
else:
    from multiprocessing import Pool
    with Pool(4) as p:G=p.map(momento,range(108))
    guardar(np.stack(G),[42,42,41]*36,'rP/press-banca-con-barra-cerrado-mujer.webp',90);print('listo')
