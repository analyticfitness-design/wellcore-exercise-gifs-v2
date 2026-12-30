"""193 brazos en W boca abajo: de y-t-w en banco inclinado (hombre y mujer) se quita el banco y se acuesta sobre colchoneta. python3 b3_w.py h|m [ver|foto]"""
import sys,numpy as np,cv2,multiprocessing as mp
from reparar import leer
def poli(H,W,P,b=.7):
    e=W/560;z=np.zeros((H,W),np.uint8);cv2.fillPoly(z,[(np.array(P,float)*e*16).round().astype(np.int32)],255,cv2.LINE_AA,4);return cv2.GaussianBlur(z.astype(np.float32)/255,(0,0),b)
D=dict(
 h=dict(src='y-t-w-boca-abajo-en-banco-inclinado',
  B=[(423,196),(468,196),(468,330),(440,340),(560,480),(560,752),(175,752),(150,695),(135,640),(150,600),(170,590),(200,560),(232,500),(240,493),(247,485),(251,478),(259,468),(268,460),(278,451),(282,442),(281,433),(285,428),(292,428),(298,420),(303,410),(307,400),(310,385),(313,375),(317,360),(320,355),(322,340),(319,325),(330,300),(360,270),(390,240),(400,215)],
  B2=[[(186,447),(196,447),(208,443),(204,456),(199,467),(194,478),(186,478)]],
  K=[[(126,600),(138,597),(150,599),(160,603),(168,601),(171,612),(172,620),(178,626),(183,632),(200,634),(206,640),(205,651),(193,662),(180,665),(141,657),(118,653),(104,646),(102,642),(110,631),(119,609)]],
  cab=[(385,185),(400,178),(433,179),(430,186),(424,190),(421.5,196),(419.5,200.5),(415,204),(410,207),(404,208),(398,206.5),(392,200)],mov=(1.5,8),k0=41,k1=46))
def separa(f,c,k):
    """deja solo la persona (RGBA float sin premultiplicar)"""
    H,W=f.shape[:2];q=(k-c['k0'])/(c['k1']-c['k0']);s=f[...,:3].astype(np.float32)
    rb=cv2.GaussianBlur(s[...,0]-s[...,2],(0,0),.6);tib=np.clip((rb-13)/13,0,1)*np.clip((cv2.GaussianBlur(s[...,0],(0,0),.6)-58)/16,0,1)
    B=poli(H,W,c['B']);K=np.zeros((H,W),np.float32)
    for P in c['K']:K=np.maximum(K,poli(H,W,P))
    K=np.maximum(K,poli(H,W,np.array(c['cab'])+np.array(c['mov'])*q))
    piel=(tib*(f[...,3]>0)).astype(np.float32)
    piel=cv2.morphologyEx(piel,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));piel=cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    huec=(piel<.5).astype(np.uint8);n,l,st,_=cv2.connectedComponentsWithStats(huec,connectivity=4)
    chico=np.isin(l,[i for i in range(1,n) if st[i,4]<260]);piel=np.maximum(piel,(chico&(f[...,3]>200)).astype(np.float32))
    for P in c.get('B2',[]):B=np.maximum(B,poli(H,W,P))
    piel=cv2.GaussianBlur(cv2.erode(piel,np.ones((2,2),np.uint8)),(0,0),.7)
    keep=1-B*(1-np.maximum(piel,K))
    a=f[...,3].astype(np.float32)*keep
    n,l,st,_=cv2.connectedComponentsWithStats((a>40).astype(np.uint8));big=np.isin(l,[i for i in range(1,n) if st[i,4]>600])
    a*=cv2.dilate(big.astype(np.uint8),np.ones((3,3)))
    g=f.astype(np.float32).copy();g[...,3]=a;return g
D['h'].update(
 mus=[([(362,178),(353,202),(376,215),(362,232),(340,238),(318,252),(297,274),(297,248),(289,232),(283,208),(299,195),(330,189),(350,181)],37,(1,3),1.),
      ([(377,208),(398,205),(415,219),(421,238),(406,237),(391,229),(376,220)],32,(2,8),.95),
      ([(253,222),(261,206),(279,195),(290,202),(283,217),(268,229),(254,235)],-38,(3,3),.95)],
 brazos=[[(170,140),(252,140),(296,200),(288,235),(235,295),(175,295)],[(385,238),(418,214),(455,238),(505,190),(560,190),(560,305),(465,325),(410,312),(386,272)]],
 eje=((60,648),(438,118)),ancho=(112,94))
D['m']=dict(src='y-t-w-boca-abajo-en-banco-inclinado-mujer',k0=43,k1=48,
  B=[(129,139),(80,139),(80,195),(100,212),(108,240),(112,300),(0,300),(0,752),(358,752),(357,688),(355,676),(360,668),(369,662),(374,648),(377,634),(382,624),(380,610),(376,598),(372,591),(364,582),(350,560),(338,540),(330,520),(322,500),(309,481.6),(302,471),(297,464),(284,456),(275,448),(268,439),(261,428),(252,417),(246,407),(241.6,396),(240.7,385),(240,379),(237,375),(234.5,362),(234.5,345),(231.5,333),(230,323),(225,316),(223.5,312.5),(222,307),(214.7,300),(207.5,291),(201,282),(199,280.5),(193,279),(184,277),(178,270),(170,261),(170,254),(167,248),(165,235),(162,190),(160,184),(155,181.5),(150,178),(147,173.5),(142,170),(141,163),(138.5,154),(133,147)],
  B2=[[(341,406),(352,412),(378,438),(378,458),(349,458),(343,430)]],
  K=[[(371,590),(379,600),(381,616),(383,624),(378,634),(374,648),(369,662),(360,668),(355,676),(357,688),(370,700),(400,705),(430,690),(445,660),(430,620),(405,585)]],
  cab=[(129,139),(133,147),(138.5,154),(141,163),(142,170),(147,173.5),(150,178),(155,181.5),(160,184),(170,180),(170,140),(140,128)],mov=(0,1.5),
  logos=[(216,166,244,192),(232,306,256,332)],
  mus=[([(190,176),(204,168),(217,172),(231,192),(235,208),(231,219),(220,229),(207,237),(197,222),(192,200)],40,(0,1),1.),
       ([(243,170),(262,168),(281,178),(293,193),(291,208),(285,221),(270,219),(259,209),(250,195)],-30,(2,1),1.),
       ([(150,198),(157,185),(173,178),(187,184),(183,197),(170,209),(156,213)],-42,(0,2),.95),
       ([(286,181),(299,183),(313,192),(324,206),(313,210),(300,200),(290,194)],35,(-2,0),.95)],
  brazos=[[(0,185),(130,185),(175,200),(188,245),(160,305),(0,305)],[(300,165),(345,155),(385,165),(405,130),(465,140),(465,250),(390,275),(330,260)]],
  eje=((486,680),(147,77)),ancho=(120,94))
def sin_logos(f,c):
    e=f.shape[1]/560;f=f.copy()
    for b in c.get('logos',[]):
        x0,y0,x1,y1=[int(v*e) for v in b];r=f[y0:y1,x0:x1];q=r[...,:3].astype(int)
        m=cv2.dilate(((q.max(-1)>62)&(q.max(-1)-q.min(-1)<42)).astype(np.uint8),np.ones((5,5),np.uint8));r[...,:3]=cv2.inpaint(r[...,:3].copy(),m,4,cv2.INPAINT_TELEA)
    return f
def bloque(P,d):return np.array(P[0],float)+np.array(P[2])*d
def nombre(q):return 'brazos-en-w-boca-abajo'+('-mujer' if q=='m' else '')
def prepara(q):
    """cuadros separados y los intermedios (RIFE), guardados"""
    from a3_vfi import medio;from pose import pre
    c=D[q];F,_=leer(f"g/{c['src']}.webp");k0,k1=c['k0'],c['k1'];A=[pre(separa(sin_logos(F[k],c),c,k)) for k in range(k0,k1+1)];L=[]
    for a,b in zip(A,A[1:]):L+=[a,medio(a,b,.5)]
    L.append(A[-1]);np.savez_compressed(f'v/b3_w_{q}.npz',L=np.stack(L).clip(0,255).round().astype(np.uint8))
def colchon(c,T):
    """colchoneta vista desde arriba, a lo largo del cuerpo. devuelve RGBA premultiplicado float 560x752"""
    N,Fa=[np.array(x,float) for x in c['eje']];a=(Fa-N)/np.linalg.norm(Fa-N);p=np.array([-a[1],a[0]]);wn,wf=c['ancho']
    if p[0]<0:p=-p
    Q=np.float32([Fa-p*wf,Fa+p*wf,N+p*wn,N-p*wn]);Q=np.float32(Q*T[0]+T[1:])
    k=4;W,L=int((wn+wf)*k),int(np.linalg.norm(Fa-N)*k);z=np.zeros((L,W),np.uint8);r=18*k
    cv2.rectangle(z,(r,0),(W-1-r,L-1),255,-1);cv2.rectangle(z,(0,r),(W-1,L-1-r),255,-1)
    for x in(r,W-1-r):
        for y in(r,L-1-r):cv2.circle(z,(x,y),r,255,-1,cv2.LINE_AA)
    z=cv2.copyMakeBorder(z,8,8,8,8,cv2.BORDER_CONSTANT);H2,W2=z.shape
    g=np.random.default_rng(7).normal(size=z.shape).astype(np.float32);g=cv2.GaussianBlur(g,(0,0),2.2);g/=g.std()
    dist=cv2.distanceTransform((z>127).astype(np.uint8),cv2.DIST_L2,5);borde=np.clip(1-(dist-3*k)/(2.2*k),0,1)*np.clip(dist/k,0,1)
    Y,X=np.mgrid[:H2,:W2];luz=1-(X/W2*.5+Y/L*.5)
    col=40+g*1.8+9*luz+13*borde
    M=cv2.getPerspectiveTransform(np.float32([(8,8),(8+W-1,8),(8+W-1,8+L-1),(8,8+L-1)]),Q*2)
    al=cv2.warpPerspective(z.astype(np.float32)/255,M,(1120,1504),flags=cv2.INTER_LINEAR);co=cv2.warpPerspective(col.astype(np.float32),M,(1120,1504),flags=cv2.INTER_LINEAR)
    out=np.zeros((1504,1120,4),np.float32)
    for dy in range(int(14*T[0]),0,-2):                        # canto
        s=cv2.warpAffine(al,np.float32([[1,0,dy*.25],[0,1,dy]]),(1120,1504));out=out*(1-s[...,None])+np.dstack([s*23,s*23,s*24,s*255])
    top=np.dstack([co*al,co*al,(co+1.5)*al,al*255]).astype(np.float32);out=top+out*(1-al[...,None])
    return cv2.resize(out,(560,752),interpolation=cv2.INTER_AREA)
def mueve(a,dx,dy,s):return cv2.GaussianBlur(cv2.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(560,752)),(0,0),s)
def sombrea(mat,al,br,d):
    cuerpo=al*(1-br);brazo=al*br
    s=(1-.42*mueve(cuerpo,3,5,3))*(1-.34*mueve(cuerpo,9,16,11))*(1-.52*mueve(brazo,4+11*d,7+20*d,3.5+6*d)*(1-.25*d))
    o=mat.copy();o[...,:3]*=s[...,None];return o
def caja(q):
    c=D[q];L=np.load(f'v/b3_w_{q}.npz')['L'];al=(L[...,3].max(0)>40);ys,xs=np.where(al);x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
    m=colchon(c,np.array([.5,140,188]))[...,3]>40;ys,xs=np.where(m);X=(xs-140)/.5;Y=(ys-188)/.5
    x0,x1,y0,y1=min(x0,X.min()),max(x1,X.max()),min(y0,Y.min()),max(y1,Y.max());print('caja',x0,x1,y0,y1)
    s=min(1.0,540/(x1-x0),728/(y1-y0));return np.array([s,280-s*(x0+x1)/2,376-s*(y0+y1)/2])
_C=None
def _uno(i):cv2.setNumThreads(1);return _C(i)
def render(q,foto=False):
    from pose import pre,des,pol,ciclo;from musculo import encender,fibras;from fluir import entre2;from reparar import guardar;import orilla
    c=D[q];L=np.load(f'v/b3_w_{q}.npz')['L'].astype(np.float32);T=caja(q);mat=colchon(c,T);n=120;o=[]
    FB=[fibras((752,560),m[1],3+i,2.1,18) for i,m in enumerate(c['mus'])]
    M=np.float32([[T[0],0,T[1]],[0,T[0],T[2]]]);brz=pol(752,560,c['brazos'],6).astype(np.float32);cache={}
    global _C
    def cuadro(i):
        d=ciclo(i,n,(0,0),(.05,0),(.40,1),(.67,1),(.99,0));v=.035*np.sin(2*np.pi*(i/n-.40)/.27*2) if .40<i/n<.67 else 0
        u=np.clip((d-v*d)*(len(L)-1),0,len(L)-1);a=min(int(u),len(L)-2);f=u-a
        if f<.02:g=L[a]
        elif f>.98:g=L[a+1]
        else:
            A,B=cache.setdefault(a,(des(L[a]),des(L[a+1])));g=entre2(A,B,f)
        dd=u/(len(L)-1)
        capas=[(pol(752,560,[bloque(m,dd)],3.5).astype(np.float32),FB[j],m[3]) for j,m in enumerate(c['mus'])]
        w=encender((g/255.).astype(np.float32),capas,.32+.6*dd);w[...,:3]=np.minimum(w[...,:3],w[...,3:])
        h=cv2.warpAffine((w*255).astype(np.float32),M,(560,752),flags=cv2.INTER_CUBIC).clip(0,255);h[...,:3]=np.minimum(h[...,:3],h[...,3:])
        h=orilla.orilla(des(h)).astype(np.float32);an=np.clip((h[...,3]-44)*255/211,0,255);h[...,3]=an;h=pre(h);al=h[...,3]/255;br=cv2.warpAffine(brz,M,(560,752))
        fondo=sombrea(mat,al.astype(np.float32),br,float(dd));r=h+fondo*(1-h[...,3:]/255);return des(r)
    _C=cuadro
    with mp.get_context('fork').Pool(4) as P:o=P.map(_uno,[0,14,54] if foto else range(n),chunksize=1)
    guardar(np.stack(o),80 if foto else [42,42,41]*(n//3),(f'v/b3_f_' if foto else 'rF/')+nombre(q)+'.webp',90)
if __name__=='__main__':
    q=sys.argv[1];c=D[q];ver=sys.argv[2:]
    if ver and ver[0]=='ver':
        from PIL import Image
        F,_=leer(f"g/{c['src']}.webp");L=[]
        for k in [int(x) for x in ver[1:]]:
            g=separa(sin_logos(F[k],c),c,k);a=g[...,3:]/255;L.append((g[...,:3]*a+np.array([255,0,255])*(1-a)).clip(0,255).astype(np.uint8))
        Image.fromarray(np.hstack(L)).save(f'v/b3_w7_{q}.jpg',quality=93)
    elif ver and ver[0]=='prepara':prepara(q)
    else:
        cv2.setNumThreads(0);render(q,bool(ver))
