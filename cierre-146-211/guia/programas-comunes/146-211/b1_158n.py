"""158 mujer v3: Silvia en banco dentro de la maquina Smith del hombre (a2_smithm). python3 b1_158n.py ver|todo"""
import sys,os,time;A_=sys.argv[1];sys.argv=['x','no']
exec(open('/home/user/w/b1_158.py').read().replace("ARG=sys.argv[1];","ARG='no';").split("if ARG=='ver':")[0].replace("z=sobre(sobre(redondo(af,v),sobre(redondo(lej,w_),cp)),z);","z=sobre(alisa(sobre(redondo(af,v),sobre(redondo(lej,w_),cp)),EF),z);"))
H1=np.array((390.,290.))
def alisa(p,c):
    d=np.round(des(p)).astype(np.uint8);a=d[...,3];k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19));cl=cv2.morphologyEx(a,cv2.MORPH_CLOSE,k)
    zona=np.hypot(X-c[0],Y-c[1])<24;liso=np.clip((cv2.GaussianBlur(cl.astype(np.float32),(0,0),2.8)-128)*3+128,0,255).astype(np.uint8);cl=np.where(zona,liso,a).astype(np.uint8);mf=((cl.astype(int)-a>40)&zona).astype(np.uint8)
    rgb=cv2.inpaint(d[...,:3].copy(),((a<235)&(cv2.dilate(mf,np.ones((3,3)))>0)).astype(np.uint8),4,cv2.INPAINT_TELEA)
    hay=cv2.dilate(mf,np.ones((3,3)))>0
    return pre(np.dstack([np.where(hay[...,None],rgb,d[...,:3]),np.where(zona,cl,a)]).astype(np.uint8)).astype(np.float32)
DIR=(H1-H0)/np.linalg.norm(H1-H0)
def vacio(*a,**k):return np.zeros((H,W,4),np.float32)
marco=riel2=carro=viga=vacio
def tr(a,b,r,c=(112,112,115)):return trazo(H,W,[a,b],[r,r],c,[(-.5,-.3,(70,70,73)),(.0,.22,(140,140,143))])
def poli_(P,b=.6):
    m=np.zeros((H,W),np.float32);cv2.fillPoly(m,[np.round(np.array(P,float)*16).astype(np.int32)],1.,cv2.LINE_AA,4);return cv2.GaussianBlur(m,(0,0),b)
m=np.load('v/b1_158_maq.npy').astype(np.float32)
m=m*(1-poli_([(214,462),(559,462),(559,700),(214,700)]))[...,None]
atras=sobre(tr((332,398),(332,512),9),tr((214,478),(398,522),8))
atras=sobre(tr((258,385),(222,480),8),atras)
atras=sobre(tr((398,522),(408,526),10,(30,30,32)),atras)
MAQ=sobre(m,atras)
K=.80;TX,TY=18.,122.;S=1.15;OX,OY=3.,-20.
def esc(p,s,tx,ty):
    z=np.clip(cv2.warpAffine(p,np.float32([[s,0,tx],[0,s,ty]]),(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
FONDO=esc(MAQ,S,OX,OY)
_z=(poli_([(381,368),(397,368),(397,404),(381,404)],.6)>.5)&(des(FONDO)[...,3]>120)&(des(FONDO)[...,:3].max(-1)<60)
FONDO=np.where(_z[...,None],np.array((108,108,111,255.)),FONDO).astype(np.float32)
RIEL=esc(m*poli_([(184,60),(203,60),(206,449),(186,449)])[...,None],S,OX,OY)
CAR=m*poli_([(176,455),(204,452),(206,478),(196,484),(176,474)])[...,None]
piezas()['pl']=np.zeros((H,W,4),np.float32)      # el disco lejano se dibuja al final: en la escena salia cortado
def disco_lejano(c,r):
    z=np.zeros((H,W,4),np.float32)
    for k,col in ((1.,(22,22,24)),(.91,(52,52,56)),(.83,(27,27,29)),(.30,(60,60,64)),(.17,(96,96,100)),(.08,(34,34,36))):
        m_=np.zeros((H,W),np.float32);cv2.ellipse(m_,(int(c[0]*16),int(c[1]*16)),(int(r*k*16),int(r*k*16)),0,0,360,1.,-1,cv2.LINE_AA,4)
        z=sobre(np.dstack([np.array(col,np.float32)*m_[...,None],m_*255]).astype(np.float32),z)
    return z
def cuadro(f,lv):
    EN,HN,EF,HF=estado(f);a,b=extremos(HN)
    p=esc(escena(f,lv).astype(np.float32),K,TX,TY)
    disco=esc(mueve(piezas()['pc'],*(a-(313,180))),K,TX,TY)
    c=b+(b-a)/np.linalg.norm(b-a)*8;oc=np.array((K*c[0]+TX,K*c[1]+TY))
    z=sobre(disco_lejano(oc,43.5*K),FONDO)
    tope=oc-(b-a)/np.linalg.norm(b-a)*3
    z=sobre(p,z);z=sobre(RIEL,z)
    m_=np.zeros((H,W),np.float32);cv2.circle(m_,(int(oc[0]*16),int(oc[1]*16)),int(5*16),1.,-1,cv2.LINE_AA,4);z=sobre(np.dstack([np.array((70,70,74.),np.float32)*m_[...,None],m_*255]).astype(np.float32),z)
    ya=K*(a[1]+(b[1]-a[1])*.08)+TY
    z=sobre(esc(CAR,S,S*0+(193*S+OX)-190*S,ya-467*S),z)
    z=sobre(disco,z)
    return orilla.orilla(des(np.round(z).clip(0,255)),1)
if A_=='ver':
    G=Image.new('RGBA',(560*4,752),(120,190,120,255))
    for i,f in enumerate((0,.33,.66,1)):G.alpha_composite(Image.fromarray(cuadro(f,.4+.6*f)),(560*i,0))
    G.convert('RGB').save('v/b1_158.jpg',quality=92)
else:
    T0=time.time();n=108;r=recorrido(n,.41,.08,.46);G=[]
    for j in range(n):
        q=f'v/b1_158n_{j:03d}.npy'
        if os.path.exists(q) and os.path.getmtime(q)>os.path.getmtime('b1_158n.py'):G.append(np.load(q));continue
        if time.time()-T0>40:print('falta, repetir',j);sys.exit()
        a=cuadro(float(r[j]),.36+.62*float(r[j])+.03*np.sin(j*1.3));np.save(q,a);G.append(a)
    guardar(np.stack(G),[42,42,41]*36,'rD/jm-press-en-banca-en-smith-mujer.webp',90);print('listo')
