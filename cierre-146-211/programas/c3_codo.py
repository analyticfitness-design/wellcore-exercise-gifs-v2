"""c3_codo.py: crunch codo a rodilla mujer CON GIRO (codo lejano arriba, hacia la rodilla contraria). Parte de a3_piernas.codo.
python3 c3_codo.py foto | ini fin | junta"""
import sys,numpy as np,cv2
sys.path.insert(0,'.')
exec(open('a3_piernas.py').read().split("if __name__")[0])
import orilla
q='m';T=(.84,78,170);cu,mu,pi,K=capas(q,T);M_=musculo(q,cu,K);fb=fibras((752,560),20);N=108
cu=cu*(1-pol(752,560,[K['M']([(488,379),(498,377),(505,375.5),(512,373),(520,370.5),(526,368),(529.5,366.5),(534,367),(550,440),(488,445)])],.4)[...,None])
def pm(P,s=.6):
    m=np.zeros((752*4,560*4),np.uint8);cv2.fillPoly(m,[np.round(np.array(P,float)*4+1.5).astype(np.int32)],255);a=cv2.resize(m,(560,752),interpolation=cv2.INTER_AREA).astype(np.float32)/255;return cv2.GaussianBlur(a,(0,0),s)
# coordenadas de la capa del torso
LEJOS=[(376,386),(392,376),(412,380),(440,390),(450,397),(440,400),(434,408),(431,416),(431,422),(436,427),(438,437),(428,443),(415,439),(400,438),(388,424),(377,408)]
CARA=[(458,366),(447,379),(440,388),(436,392),(434,400),(431,409),(433,415),(431,420),(440,424),(448,427),(470,442),(525,440),(525,355),(475,352)]
CERCA=[(444,450),(452,442),(467,440),(490,445),(503,446),(501,438),(494,430),(485,431),(480,424),(488,407),(500,401),(517,412),(534,430),(556,450),(553,470),(531,491),(498,501),(462,504),(444,488),(440,466)]
PERFIL=[(412,356),(462,362),(455,370),(449,378),(445,384),(442,389),(437,394),(432.5,399),(436,402),(431,407),(433.5,412),(430.5,416),(433,421),(440,426),(437,432),(412,434)]
def lisa(p,r=1.6):
    """borde parejo: quita el dentado que dejo el recorte contra el bosu"""
    a=p[...,3];g=cv2.GaussianBlur(a,(0,0),r);n=np.clip((g/255-.36)/.32,0,1)*255;m=np.minimum(a,n)
    return (p*(m/np.maximum(a,1e-3))[...,None]).astype(np.float32)
def sin_reloj(a):
    """la copia espejo no lleva el reloj ni el pelo de detras de la mano"""
    r=des(a);osc=(r[...,:3].max(-1)<78);zona=np.zeros(osc.shape,bool);zona[392:446,470:540]=True;zona[417:435,492:520]=False
    pelo=cv2.dilate((osc&zona).astype(np.uint8),np.ones((3,3)))>0
    r[...,3]=np.where(pelo,0,r[...,3]);return pre(r)
def brazo_lejos(t):
    """el brazo lejano es el cercano en espejo: corto y escondido al empezar, sube con el giro"""
    a=sin_reloj(cu*pm(CERCA,.5)[...,None])
    S0=np.array((450,466.));E0=np.array((537,455.));u=(E0-S0)/np.linalg.norm(E0-S0);nv=np.array((-u[1],u[0]))
    S=np.array((428,452.))*(1-t)+np.array((431,444.))*t
    ang=np.radians(-126+14*t);L=62+30*t;v=np.array((np.cos(ang),np.sin(ang)));w=np.array((-v[1],v[0]))
    # p-S0 = x*u+y*nv  ->  S + x*(L/L0)*v - y*w (espejo)
    L0=np.linalg.norm(E0-S0);sx=L/L0;sy=.78+.1*t
    A=np.column_stack([sx*v,-sy*w])@np.vstack([u,nv]);M=np.c_[A,S-A@S0].astype(np.float32)
    z=cv2.warpAffine(lisa(a),M,(560,752),flags=cv2.INTER_CUBIC).clip(0,255)
    z[...,:3]*=.86
    # la raiz del brazo queda detras del pecho: nada asoma por debajo del hombro
    z*=1-pm([(360,448),(405,448),(428,462),(440,490),(360,490)],1.0)[...,None]
    return z
pt=PI([0,.5,1],[(21,3),(4,-3),(-15,-8)]);pn=PI([0,.4,1],[(32,31,-31),(50,46,-14),(76,46,0)]);pl=PI([0,1],[(32,31,-31),(34,29.5,-29.5)]);s=np.array((-26,-9))*T[0]
def suav(x):x=float(np.clip(x,0,1));return x*x*(3-2*x)
def torso_giro(c,t):
    """torso sin el brazo lejano + el brazo nuevo detras; el pecho se abre hacia la camara y el codo cercano baja"""
    lej=pm(LEJOS,.5)*(1-pm(CARA,.5))
    base=c*((1-lej)*(1-pm(PERFIL,.45)))[...,None]
    fijo=[(300,500),(330,460),(320,540),(360,520),(380,490),(420,500),(520,520),(560,300),(300,300),(560,440),(240,400),(505,505)]
    mov=[((366,441),(1,-9)),((380,431),(2,-11)),((402,424),(2,-9)),((425,432),(1,-4)),
         ((370,462),(1,-5)),((400,455),(2,-5)),((432,462),(1,0)),((390,482),(0,0)),
         ((537,455),(-8,15)),((525,475),(-7,13)),((518,430),(-4,9)),((488,428),(0,3)),((485,485),(-2,6)),((462,462),(0,4)),
         ((436,400),(-1,4)),((470,368),(3,4)),((448,424),(-1,3)),((500,390),(2,4))]
    P=fijo+[p for p,_ in mov];Q=fijo+[(p[0]+d[0]*t,p[1]+d[1]*t) for p,d in mov]
    base=deforma(base.astype(np.float32),P,Q,liso=1.)
    return sobre(base,brazo_lejos(t).astype(np.float32))
def cuadro(i,base=False):
    x=min(max(ciclo(i,N,(0,0),(.42,1),(.54,1),(.96,0)),0),1);x=x*.985+.0075+.0075*np.sin(6*np.pi*i/N)
    t=suav((x-.06)/.9)
    c=torso_giro(tono(q,cu,M_,fb,.4+.55*x),t)
    b=torso(c.astype(np.float32),K,*pt(x),(338,398))
    a=pn(x);n1,_=pierna(mu,tobillo(pi,K,a[2]),K,a[0],a[1],(0,0));a=pl(x);l1,_=pierna(mu,tobillo(pi,K,a[2]),K,a[0],a[1],s)
    return orilla.orilla(des(sobre(n1,sobre(b,l1*OSC))))
if __name__=='__main__':
    from PIL import Image
    if sys.argv[1]=='foto':
        ix=[int(v) for v in sys.argv[2].split(',')];G=Image.new('RGB',(len(ix)*700,560),(0,0,0))
        for k,i in enumerate(ix):
            z=Image.fromarray(cuadro(i)).crop((0,200,560,648)).resize((700,560),3);bg=Image.new('RGBA',z.size,(140,190,140,255));bg.alpha_composite(z);G.paste(bg.convert('RGB'),(k*700,0))
        G.save('v/c3_codo_foto.jpg',quality=92)
    elif sys.argv[1]=='junta':
        o=np.stack([np.load(f'v/c3tmp/k{i:03d}.npy') for i in range(N)]);guardar(o,[42,42,41]*(N//3),'rM/crunch-codo-a-rodilla-mujer.webp',90);print('listo')
    else:
        for i in range(int(sys.argv[1]),int(sys.argv[2])):np.save(f'v/c3tmp/k{i:03d}.npy',cuadro(i))
