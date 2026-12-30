"""bicicleta abdominal (h y m): la de a3_piernas + giro del tronco (hombro y codo a la rodilla contraria, cambia con el
pedaleo) + corva lisa. python3 b4_bici.py h|m ver i,j,.. | todo"""
import sys,os,time
import orilla
exec(open('a3_piernas.py').read().split("if __name__")[0])
from PIL import Image
YY_,XX_=np.mgrid[:752,:560].astype(np.float32)
# ---- giro del tronco: puntos (x,y) y corrimiento en cada extremo
TW=dict(
 h=dict(fijo=[(300,500),(300,545),(330,470),(335,560),(270,420),(240,560),(370,560),(200,400),(560,600),(560,330),(300,330),(440,590)],
   # punto: (cerca adentro -> codo lejano adelante), (lejos adentro -> hombro y codo cercanos adelante)
   mov=[((415,398),(-24,22),(12,-4)),((402,430),(-15,14),(6,-2)),((402,466),(-4,4),(-2,-4)),
        ((455,408),(-9,6),(-13,-6)),((482,420),(-8,6),(-12,-5)),((432,445),(-7,5),(-13,-5)),((466,447),(-6,5),(-13,-8)),
        ((515,470),(8,9),(-22,-32)),((490,492),(5,7),(-20,-24)),((477,462),(-2,4),(-16,-18)),((465,505),(3,5),(-15,-17)),
        ((425,490),(1,5),(-11,-15)),((430,525),(1,4),(-7,-10)),((385,480),(1,4),(-5,-8)),((385,535),(0,1),(-2,-3))]),
 m=dict(fijo=[(300,500),(300,555),(330,455),(345,545),(270,400),(240,560),(370,560),(200,360),(560,600),(560,290),(290,300),(440,590)],
   mov=[((392,390),(-24,22),(12,-5)),((398,415),(-16,15),(7,-3)),((402,448),(-4,4),(-2,-4)),
        ((455,362),(-9,6),(-13,-5)),((492,385),(-8,6),(-12,-5)),((442,398),(-7,5),(-13,-5)),((470,412),(-6,5),(-13,-7)),((505,480),(-5,5),(-10,-6)),
        ((537,450),(6,10),(-24,-32)),((500,462),(4,8),(-20,-24)),((483,420),(-3,4),(-15,-16)),((470,478),(3,6),(-13,-15)),
        ((445,462),(1,5),(-10,-14)),((440,488),(1,4),(-6,-9)),((390,460),(1,4),(-5,-8)),((390,500),(0,1),(-2,-3))]))
def gira_tronco(b,q,t):
    """t +1 rodilla cercana adentro, -1 rodilla lejana adentro"""
    c=TW[q];a=max(t,0);z=max(-t,0);P=list(c['fijo']);Q=list(c['fijo'])
    for p,u,v in c['mov']:
        P.append(p);Q.append((p[0]+u[0]*a+v[0]*z,p[1]+u[1]*a+v[1]*z))
    return deforma(b,P,Q,liso=2.)
def popliteo(n,K,gt,gs,off,peso):
    """contorno liso detras de la rodilla a medio doblar: curva entre la cara de atras del muslo y la de la pantorrilla"""
    if peso<=0:return n
    d=np.array(off,float);dk=gira([K['kn']],K['cad'],gt,*d)[0]-K['kn'];kn=K['kn']+dk;k=K['k']
    a=gira(K['M']([K['c']['bm']]),K['cad'],gt,*d)[0];b=gira(K['M']([K['c']['bp']]),K['kn'],gs,*dk)[0]
    hip=np.array(K['cad'])+d;an=gira([K['an']],K['kn'],gs,*dk)[0]
    u=(kn-hip)/np.linalg.norm(kn-hip);v=(an-kn)/np.linalg.norm(an-kn)
    A=np.c_[u,-v]
    if abs(np.linalg.det(A))<.2:return n
    s=np.linalg.solve(A,b-a);C=a+u*s[0];C=C+((a+b)/2-C)*.12
    tt=np.linspace(0,1,40)[:,None];cur=(1-tt)**2*a+2*tt*(1-tt)*C+tt**2*b
    def pol_(P):
        m=np.zeros((752,560),np.uint8);cv2.fillPoly(m,[np.round(np.array(P)*16).astype(np.int32)],255,cv2.LINE_AA,4);return m.astype(np.float32)/255
    nn=(a+b)/2-kn;nn=nn/np.linalg.norm(nn)
    dentro=pol_(list(cur)+[kn]);fuera=pol_(list(cur)+[b+nn*30,a+nn*30])
    fuera=fuera*(1-cv2.dilate(dentro,np.ones((3,3))))
    al=n[...,3]/255.
    obj=np.clip(al+np.clip(dentro-al,0,1),0,1)*(1-fuera)
    if peso>=1: nuevo=obj
    else:
        def sdf(a_):
            q=(a_>.5).astype(np.uint8);return cv2.distanceTransform(1-q,cv2.DIST_L2,5)-cv2.distanceTransform(q,cv2.DIST_L2,5)
        f0,f1=sdf(al),sdf(obj);nuevo=np.clip(.5-((1-peso)*f0+peso*f1),0,1)
        nuevo=np.where(np.abs(obj-al)<.02,al,nuevo)
    rgb=des(n)[...,:3].astype(np.uint8)
    fil=cv2.inpaint(np.ascontiguousarray(rgb),((al<.97)).astype(np.uint8)*255,5,cv2.INPAINT_TELEA).astype(np.float32)
    fil=cv2.GaussianBlur(fil,(0,0),1.2)*.93
    mezcla=np.clip((al-.6)/.37,0,1)[...,None]
    col=rgb.astype(np.float32)*mezcla+fil*(1-mezcla)
    sal=n.copy();cambia=(np.abs(nuevo-al)>.02)
    sal[cambia]=np.dstack([col*nuevo[...,None],nuevo*255]).astype(np.float32)[cambia]
    return sal.astype(np.float32)
def peso_(gt,gs):
    r=gs-gt
    return float(np.clip((r-12)/14,0,1)*np.clip((80-r)/10,0,1))
def bici(q,ix):
    T,piv,G,C,nom,A=dict(m=((.84,80,160),(338,398),6,-7,'bicicleta-abdominal-mujer',dict(d=(56,42),e=(-9,80))),h=((.88,62,170),(335,440),0,-24,'bicicleta-abdominal',dict(d=(42,24),e=(-26,57))))[q]
    cu,mu,pi,K=capas(q,T);m=musculo(q,cu,K);fb=fibras((752,560),20);n=120;s=np.array([-7,-5])*T[0];T0=time.time()
    os.makedirs(f'/tmp/b4_bi{q}',exist_ok=True);o={}
    for i in ix:
        f=f'/tmp/b4_bi{q}/{i:03d}.npy'
        if os.path.exists(f):o[i]=np.load(f);continue
        if time.time()-T0>42:return None
        w=2*np.pi*i/n;x=.5+.5*np.sin(np.pi/2*np.cos(w)*1.0)/1.0;y=1-x;tq=[a+(b-a)*x for a,b in zip(A['e'],A['d'])];tl=[a+(b-a)*y for a,b in zip(A['e'],A['d'])]
        v=np.sin(w);tq[1]-=9*v;tl[1]+=9*v;tq[0]+=4*v;tl[0]-=4*v
        tw=2*x-1
        b=tono(q,cu,m,fb,.62+.33*abs(np.cos(w))**1.5);b=torso(b,K,G+1.2*np.cos(w),C-1.6*abs(tw),piv);b=gira_tronco(b.astype(np.float32),q,tw)
        n1,_=pierna(mu,pi,K,*tq,(0,0));l1,_=pierna(mu,pi,K,*tl,s)
        n1=popliteo(n1,K,*tq,(0,0),peso_(*tq));l1=popliteo(l1,K,*tl,s,peso_(*tl))
        z=orilla.orilla(des(sobre(n1,sobre(b,l1*OSC))));np.save(f,z);o[i]=z
    return o,nom
if __name__=='__main__':
    q=sys.argv[1]
    if sys.argv[2]=='ver':
        J=eval(sys.argv[3]);import shutil
        r=bici(q,J)
        g=Image.new('RGB',(400*len(J),320))
        for j,i in enumerate(J):
            im=Image.fromarray(r[0][i]);bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);g.paste(bg.crop((150,300,550,620)).convert('RGB'),(400*j,0))
        g.save(f'v/b4_bi_{q}.png')
    else:
        r=bici(q,range(120))
        if r is None:print('falta, repetir');sys.exit()
        o,nom=r;os.makedirs('rG',exist_ok=True);guardar(np.stack([o[i] for i in range(120)]),[42,42,41]*40,f'rG/{nom}.webp',90);print('listo')
