"""158 JM press en Smith, MUJER. Silvia en banco (piezas de b1_165), barra en riel recto y maquina Smith dibujada.
python3 b1_158.py ver|todo"""
import sys
ARG=sys.argv[1];sys.argv=['x','no']
exec(open('/home/user/w/b1_165.py').read().split("if __name__=='__main__':")[0])
H0,H1=np.array((392.,176.)),np.array((372.,290.))
def estado(f):
    HN=H0+(H1-H0)*f
    codo=lambda ph:S_N+np.array([-86*np.sin(ph),-112*np.cos(ph)])+(2,3)*np.array(1-f)
    A=np.radians(np.linspace(-20,95,1151));d=np.array([abs(np.linalg.norm(HN-codo(a))-128.5) for a in A]);ok=np.where(d<d.min()+.3)[0];ph=A[ok[0]];EN=codo(ph)
    top=S_N+np.array([-86*np.sin(np.radians(-7)),-112*np.cos(np.radians(-7))])+(2,3)
    EF=E_F+(EN-top)*np.array([.74,.93]);HF=HN+np.array([60.,-13.])
    return EN,HN,EF,HF
DIR=(H1-H0)/np.linalg.norm(H1-H0)
def extremos(HN):
    HF=HN+np.array([60.,-13.]);ca=HN+np.array([-88.,17.]);cb=HF+np.array([63.,-14.]);u=(cb-ca)/np.linalg.norm(cb-ca);return ca-u*62,cb+u*4
GR=[(-.5,-.28,(70,70,74)),(-.12,.2,(188,188,192)),(.3,.5,(84,84,88))]
def riel(x,y0,y1,r=7.5,col=(132,132,136)):
    a=np.array((x,y0),float);b=a+DIR*((y1-y0)/DIR[1]);return trazo(H,W,[a,b],[r,r],col,GR)
def viga(a,b,r,col=(46,46,50)):return trazo(H,W,[a,b],[r,r],col,[(-.5,-.25,(24,24,27)),(-.1,.14,(84,84,90))])
def en_riel(P0,y):return P0+DIR*((y-P0[1])/DIR[1])
E0,F0=extremos(H0)
# pies de los rieles y marco
NA,NB=en_riel(E0+(20,-5),56),en_riel(E0+(20,-5),662);FA,FB=en_riel(F0+(-4,1),40),en_riel(F0+(-4,1),548)
def marco():
    z=viga(FB,NB,13)                                   # travesano del piso
    for P in (NB,FB):z=sobre(viga(P+(-30,6),P+(34,-6),12),z)
    z=sobre(viga(NA,FA,11),z)                            # travesano de arriba
    return z
def riel2(a,b):return trazo(H,W,[a,b],[10,10],(140,140,145),GR)
def carro(P):
    z=viga(P-DIR*18,P+DIR*18,14,(58,58,63));return sobre(trazo(H,W,[P-(10,-1),P+(10,-1)],[6,6],(150,150,154),GR),z)
def escena(f,lv):
    D=piezas();EN,HN,EF,HF=estado(f);a,b=extremos(HN)
    lej=pon(D['uf'],S_F,E_F,S_F,EF);af=pon(D['af'],E_F,H_F,EF,HF);an=pon(D['an'],E_N,H_N,EN,HN);un=pon(D['un'],S_N,E_N,S_N,EN)
    def codo(p,E,H_):
        v=(H_-E)/np.linalg.norm(H_-E);t=(X-E[0])*v[0]+(Y-E[1])*v[1];return p*np.clip((t+5)/11,0,1)[...,None]
    an=codo(an,EN,HN);af=codo(af,EF,HF)
    u=(EN-S_N)/np.linalg.norm(EN-S_N);s=(X-S_N[0])*u[0]+(Y-S_N[1])*u[1];un=un*np.clip((s+34)/18,0,1)[...,None]
    uf=(EF-S_F)/np.linalg.norm(EF-S_F);lej=lej*np.clip(((X-S_F[0])*uf[0]+(Y-S_F[1])*uf[1]+16)/22,0,1)[...,None]
    al=lej[...,3:]/255;lej=lej*np.clip((al-.35)/.5,0,1)/np.maximum(al,1e-3)
    def luz(p,m,A0,B0,A,B,nivel):
        mm=pon(np.dstack([m*255]*4).astype(np.float32),A0,B0,A,B)[...,0]/255
        mm=mm*cv2.GaussianBlur(((p[...,0]-p[...,2]>22)&(p[...,3]>200)).astype(np.float32),(0,0),.8)
        r=np.clip((p[...,0]-p[...,1]-np.maximum(40,p[...,0]*.38))/28,0,1);ya=(r*mm).sum()/max(mm.sum(),1);l=max(0,nivel-1.15*ya)
        if l<.02:return p
        g=np.clip(encender((p/255.).astype(np.float32),[(mm*(1-.7*r),D['fb'],.9)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
    lej=luz(lej,D['tri_f'],S_F,E_F,S_F,EF,lv*.9);un=luz(un,D['tri'],S_N,E_N,S_N,EN,lv)
    pl=mueve(D['pl'],*(b+(b-a)/np.linalg.norm(b-a)*8-(500,154)));pc=mueve(D['pc'],*(a-(313,180)))
    z=sobre(riel2(FA,FB),marco())                       # marco y riel lejano
    z=sobre(carro(en_riel(FA,b[1])),z)
    for P in (en_riel(FA,extremos(H1)[1][1]+44),):z=sobre(viga(P-(12,-2),P+(12,-2),6),z)
    v=(HF-EF)/np.linalg.norm(HF-EF);w_=(S_F-EF)/np.linalg.norm(S_F-EF)
    q=np.concatenate([af,lej]);dd=np.concatenate([np.hypot(X-EF[0],Y-EF[1])]*2);q=des(q).astype(np.float32);k=(dd<24)&(q[...,3]>240)&(q[...,0]-q[...,2]>30)&(q[...,0]-q[...,1]<80)
    col=np.median(q[k][:,:3],0) if k.sum()>20 else np.array((160,105,75.))
    cap=tubo(H,W,[EF+w_*20,EF+w_*3,EF+v*18],[11.5,11,8],1.) if False else None
    from a1_base import tubo as tb
    cap=tb(H,W,[EF+w_*20,EF+w_*2,EF+v*18],[10.5,11,8.5],1.)
    n_=np.array([-v[1],v[0]]);sh=1+.16*np.clip(((X-EF[0])*n_[0]+(Y-EF[1])*n_[1])/12,-1,1)
    cp=np.dstack([np.clip(col*sh[...,None],0,255)*cap[...,None],cap*255]).astype(np.float32)
    def redondo(p,d_):
        t_=(X-EF[0])*d_[0]+(Y-EF[1])*d_[1];rr=np.clip(12.5-np.hypot(X-EF[0],Y-EF[1]),0,1);return p*np.maximum(np.clip(t_/2+.5,0,1),rr)[...,None]
    z=sobre(sobre(redondo(af,v),sobre(redondo(lej,w_),cp)),z);z=sobre(pl,z)
    z=sobre(D['t'],z)
    z=sobre(barra(a,b),z)
    puno=af*elip((HF[0]-2,HF[1]+3),23,24,.8)[...,None];z=sobre(puno,z)
    z=sobre(un,z);z=sobre(an,z)
    z=sobre(riel2(NA,NB),z)                             # riel cercano delante
    z=sobre(carro(en_riel(NA,a[1])),z)
    T_=en_riel(NA,extremos(H1)[0][1]+44);z=sobre(viga(T_-(16,-3),T_+(16,-3),7),z)
    z=sobre(pc,z)
    return np.round(z).clip(0,255)
M_=np.float32([[.86,0,42],[0,.86,62]])
if ARG=='ver':
    o=[sale(escena(f,.4+.6*f)) for f in (0,.33,.66,1)]
    g=Image.new('RGBA',(560*4,752),(120,190,120,255))
    for i,x in enumerate(o):g.alpha_composite(Image.fromarray(x),(560*i,0))
    g.convert('RGB').save('v/b1_158.jpg',quality=92)
else:
    import os,time;T0=time.time();n=108;r=recorrido(n,.41,.08,.46);G=[]
    for j in range(n):
        p=f'v/b1_158_{j:03d}.npy'
        if os.path.exists(p) and os.path.getmtime(p)>os.path.getmtime('b1_158.py'):G.append(np.load(p));continue
        if time.time()-T0>40:print('falta, repetir',j);sys.exit()
        a=sale(escena(float(r[j]),.36+.62*float(r[j])+.03*np.sin(j*1.3)));np.save(p,a);G.append(a)
    guardar(np.stack(G),[42,42,41]*36,'rD/jm-press-en-banca-en-smith-mujer.webp',90);print('listo')
