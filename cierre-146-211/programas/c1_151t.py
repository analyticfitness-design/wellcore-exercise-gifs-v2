"""151 mujer v3: cuerpo quieto; antebrazo+mano+mancuerna de una sola pieza real (press de hombro) que gira en el codo y
baja por detras de la cabeza.  python3 c1_151t.py foto x... | todo"""
import sys,pickle;A=sys.argv[1:];sys.argv=['x','no']
exec(open('/home/user/w/b1_151.py').read().split("if __name__=='__main__':")[0])
base0=pickle.load(open('/tmp/c1_151.pkl','rb'))
def salida(p):return pre(monta(p,9)).astype(np.float32)
E=np.array((213.,143.));ANG0,ANG1=30.,-87.                        # doblado (tras la cabeza) -> estirado
# pieza: brazo derecho del press de hombro, momento 8
F=carga('press-de-hombro-con-mancuerna-mujer',[8])[0]
def limpia(f):
    f=orilla.orilla(f,2,8);f=f.copy();f[...,3]=np.clip((f[...,3].astype(np.float32)-105)*255/140,0,255).astype(np.uint8);return f
P8=pre(limpia(F)).astype(np.float32)
PG=[(169,62),(180,42),(200,35),(216,42),(227,58),(233,52),(240,45),(254,45),(267,56),(275,78),(270,100),(255,111),(236,110),(229,103),(227,113),(226,134),(229,150),(229,163),(225,173),(216,180),(206,179),(201,168),(200,150),(203,133),(208,110),(208,103),(198,104),(182,98),(171,82)]
PZ=P8*poli(PG,.6)[...,None]
ES=np.array((214.,164.));A_S=float(np.degrees(np.arctan2(72-ES[1],226-ES[0])))
def gira(ang,s=1.05):
    t=np.radians(ang-A_S);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])*s
    M=np.float32(np.c_[R,E-R@ES]);z=np.clip(cv2.warpAffine(PZ,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32);z[...,:3]=np.minimum(z[...,:3],z[...,3:]);return z
yy,xx=Y,X
m_alto=np.clip((yy-149.5)/1.5,0,1).astype(np.float32);m_mezcla=np.clip((yy-146)/13,0,1).astype(np.float32)
cara=np.where(yy>=142,np.clip((xx-225.5)/1.5,0,1),0).astype(np.float32)
TOPE=poli([(190,175),(197.5,165),(199.5,157),(202.5,151),(208,147.5),(219,147.5),(224.5,151),(227,157),(229,165),(229,175)],.6)
m_alto=np.where(yy<170,TOPE,1.).astype(np.float32)*(yy>=144)
quieto=np.where(yy>=200,1.,np.maximum(cara,m_alto*(xx<227))).astype(np.float32)
arriba_brazo=(m_mezcla*m_alto*(1-cara)*np.clip((200-yy)/1,0,1)*(xx<230)).astype(np.float32)
def sin_motas(p):
    a=p[...,3];al=cv2.morphologyEx((a>60).astype(np.uint8),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    al=cv2.GaussianBlur(cv2.dilate(al,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)
    k=np.where((yy<175)&(xx>225)&(xx<300),al,1.);p=p*k[...,None]
    a=np.clip(p[...,3],0,255).astype(np.uint8);sm=cv2.GaussianBlur(cv2.medianBlur(a,5).astype(np.float32),(0,0),.5)
    zona=((yy<235)&(yy>140)&(xx>232)&(xx<300));r=np.where(zona,np.minimum(sm/np.maximum(p[...,3],1),1.),1.)
    return p*r[...,None]
def cuadro(x,lv):
    ang=ANG0+(ANG1-ANG0)*x
    B=sin_motas(salida(rojo(base0.copy(),9,lv)))
    z=B*quieto[...,None]
    g=gira(ang);z=sobre(g,z)
    sobre_pieza=np.clip(cv2.GaussianBlur(g[...,3],(0,0),.6)/255,0,1)
    z=sobre(B*(arriba_brazo*sobre_pieza)[...,None],z)
    z=sobre(B*(cara*np.clip((yy-145)/1.5,0,1))[...,None]*np.clip((B[...,3]-40)/150,0,1)[...,None],z)
    return np.round(z).clip(0,255)
def fin(z):return orilla.orilla(des(z),1)
def nivel(x,i=0):return .34+.62*x
if A[0]=='foto':
    G=[]
    for v in A[1:]:
        x=float(v);q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(fin(cuadro(x,nivel(x)))));G.append(q.convert('RGB').crop((140,0,360,260)).resize((880,1040),1))
    n=min(3,len(G));S=Image.new('RGB',(884*n,1044*((len(G)+n-1)//n)),(255,0,255))
    for i,g in enumerate(G):S.paste(g,(884*(i%n),1044*(i//n)))
    S.save('v/c1_151t_foto.jpg',quality=93)
else:
    from multiprocessing import Pool
    PS=pasos(108,47,6)
    def uno(i):return fin(cuadro(float(PS[i]),.34+.62*float(PS[i])+.03*np.sin(i*1.3)))
    with Pool(4) as p:G=p.map(uno,range(108))
    guardar(np.stack(G),[42,42,41]*36,'rK/extension-de-triceps-a-un-brazo-con-mancuerna-mujer.webp',90);print('listo')
