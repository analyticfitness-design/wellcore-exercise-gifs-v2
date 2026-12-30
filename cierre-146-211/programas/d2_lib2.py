"""libro abierto (h|m): desde arriba. El tronco pasa del perfil (dead-bug) a pecho de frente con los brazos en cruz
(circulos de hombros), la cabeza gira hacia la mano que se abre; la cadera y las rodillas no se mueven.
python3 d2_lib2.py h|m foto f1 f2 ...   |   python3 d2_lib2.py h|m a b"""
import sys,os,numpy as np,cv2
from b5_com import *
from pose import ciclo,deforma
from d2_piel import rojo_a_piel
import musculo
q=sys.argv[1]
src=open('b5_205.py').read().split("if __name__")[0]
G_={};_a=sys.argv;sys.argv=['x',q];exec(src,G_);sys.argv=_a
def suav(x):x=np.clip(x,0,1);return x*x*(3-2*x)
CFG={'h':dict(cuadro=34,cin=(297,316),wc=(293,429),S=.88,
   # puntos en la foto de frente (espejada)
   F=dict(hr=(355,190),hl=(225,190),nr=(347,220),nl=(283,218),est=(315,184),omb=(321,290),cr=(345,320),cl=(249,314),ar=(341,276),al=(255,276),cue=(295,156),cab=(299,108),men=(321,146)),
   # los mismos puntos en el perfil (dead-bug)
   A=dict(hr=(411,412),hl=(392,392),nr=(364,408),nl=(364,388),est=(388,394),omb=(320,398),cr=(297,458),cl=(289,401),ar=(328,460),al=(326,398),cue=(426,400),cab=(452,370),men=(425,380)),
   brazo=[(343,178),(360,168),(400,166),(560,150),(560,260),(420,226),(380,224),(352,218),(338,204)],
   delt=[[(200,150),(262,150),(262,188),(200,188)],[(316,156),(368,156),(368,194),(316,194)]],
   muesca=[(380,380),(394,383),(408,385),(420,388),(428,400),(384,404)],
   rojoB=[[(390,450),(412,458),(414,482),(398,498),(378,492),(368,472),(376,456)],[(392,392),(412,400),(414,426),(396,440),(374,434),(368,412),(378,398)]]),
 'm':dict(cuadro=34,cin=(285,332),wc=(277,411),S=.9,
   F=dict(hr=(337,218),hl=(241,214),nr=(323,256),nl=(271,248),est=(291,236),omb=(305,324),cr=(323,334),cl=(247,328),ar=(321,284),al=(251,282),cue=(283,196),cab=(279,140),men=(297,182)),
   A=dict(hr=(383,418),hl=(376,392),nr=(352,430),nl=(352,380),est=(366,380),omb=(290,390),cr=(278,436),cl=(276,386),ar=(315,438),al=(315,378),cue=(398,404),cab=(447,400),men=(404,390)),
   brazo=[(318,204),(332,198),(363,197),(403,193),(440,186),(560,170),(560,250),(451,213),(403,228),(363,237),(335,240),(322,232),(313,218)],
   delt=[[(194,190),(252,190),(252,224),(194,224)],[(298,194),(348,194),(348,226),(298,226)]],
   piel=[(255,292),(318,292),(318,326),(255,326)],
   muesca=[(374,396),(386,397),(400,403),(402,420),(384,428),(374,412)],
   rojoB=[[(368,434),(382,438),(390,452),(378,460),(364,450)],[(366,376),(384,379),(388,394),(374,400),(362,390)]])}
c=CFG[q]
NOM=list(c['F'])
S=c['S'];cin=c['cin'];wc=c['wc']
M=np.float32([[0,-S,wc[0]+S*cin[1]],[S,0,wc[1]-S*cin[0]]])
def pant(p):return (float(M[0,:2]@p+M[0,2]),float(M[1,:2]@p+M[1,2]))
PB={k_:pant(np.array(v,float)) for k_,v in c['F'].items()}
PA=dict(c['A'])
FIJ=[(60,60),(500,60),(60,700),(500,700),(280,40),(280,700),(200,300),(200,560)]
def prep():
    cc,k=G_['prepara'](q)
    A=k['cuerpo'].astype(np.float32)          # perfil, sin el brazo de arriba
    if q=='m':A=junta(mov(G_['brazo'](cc,k,0),(-9,1))*np.array((.74,.71,.71,1.),np.float32),A).astype(np.float32)
    n='circulos-de-hombros-y-brazos'+('' if q=='h' else '-mujer')
    f=pre(carga(n,c['cuadro'])[:,::-1].copy()).astype(np.float32)
    zona=np.clip(sum(poli(p_,1.0) for p_ in c['delt']),0,1)
    piel_z=poli(c.get('piel',[(230,160),(350,160),(350,300),(230,300)]),3)
    f=rojo_a_piel(f,zona,piel_z,u0=.5)
    B=warp(f,M)
    # la cintura se ajusta a la de la cadera de lado
    mov_={'cl':PA['cl'],'cr':PA['cr'],'al':PA['al'],'ar':PA['ar']}
    P_=[PB[k_] for k_ in NOM]+FIJ;Q_=[mov_.get(k_,PB[k_]) for k_ in NOM]+FIJ
    B=deforma(B,P_,Q_).astype(np.float32)
    for k_,v in mov_.items():PB[k_]=v
    pb=[pant(np.array(p_,float)) for p_ in c['brazo']]
    piv=PB['hr']
    br=(B*poli(pb,.8,[(piv[0],piv[1]-2,22)])[...,None]).astype(np.float32)
    B=(B*(1-poli(pb,1.0)*(1-poli([],.8,[(piv[0],piv[1]-6,20)])))[...,None]).astype(np.float32)
    corte=poli([(299,150),(560,150),(560,520),(299,520)],1.0)
    B=(B*np.maximum(corte,0)[...,None]).astype(np.float32)
    piernas=(A*(1-suav((X-296)/10))[...,None]).astype(np.float32)
    mu=poli(c['muesca'],.8)
    d_=des(A).astype(np.float32);al=d_[...,3]
    hueco=((mu>.5)&(al<230)).astype(np.uint8)
    rgbA=cv2.inpaint(d_[...,:3].clip(0,255).astype(np.uint8),cv2.dilate(hueco,np.ones((3,3))),6,cv2.INPAINT_TELEA).astype(np.float32)
    d_[...,:3]=np.where(hueco[...,None]>0,rgbA,d_[...,:3]);d_[...,3]=np.maximum(al,255*mu)
    A=pre(d_.round().clip(0,255).astype(np.uint8)).astype(np.float32)
    cuerpoA=(A*suav((X-284)/10)[...,None]).astype(np.float32)
    return cc,k,dict(A=cuerpoA,B=B,br=br,piernas=piernas,piv=np.array(piv,float),fib=k['fib'])
def morf(K,m):
    """tronco en el paso m (0 perfil .. 1 frente): el giro lo interpola RIFE."""
    if m<=.02:return K['A']
    if m>=.98:return K['B']
    import a1_vfi as V
    j=int(round(m*50));r=f'/tmp/d2_lib_{q}/m{j}.npy'
    if os.path.exists(r):return np.load(r).astype(np.float32)
    o=np.asarray(V.medio(K['A'],K['B'],j/50.),np.float32);os.makedirs(f'/tmp/d2_lib_{q}',exist_ok=True)
    np.save(r+'.tmp.npy',o.astype(np.float16));os.replace(r+'.tmp.npy',r);return o
def morf_viejo(K,m):
    if m<=.001:return K['A']
    if m>=.999:return K['B']
    PM=[tuple(np.array(PA[k_])*(1-m)+np.array(PB[k_])*m) for k_ in NOM]
    al=float(suav((m-.32)/.36))
    a=deforma(K['A'],[PA[k_] for k_ in NOM]+FIJ,PM+FIJ) if al<.999 else 0
    b=deforma(K['B'],[PB[k_] for k_ in NOM]+FIJ,PM+FIJ) if al>.001 else 0
    return (a*(1-al)+b*al).astype(np.float32)
def giro(img,piv,phi,a=.48,destino=None):
    """brazo de frente (apunta abajo en la foto) en el angulo phi: 0 arriba .. 180 abajo."""
    f=np.radians(phi);th=np.arctan2(a*np.sin(f),np.cos(f));s=np.hypot(a*np.sin(f),np.cos(f));w=1+.07*np.sin(f)
    R=np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]])
    u=np.array((0.,-1.));n=np.array((1.,0.))
    T=R@(s*np.outer(u,u)+w*np.outer(n,n))@(-np.eye(2))
    d=piv if destino is None else destino
    return warp(img,np.c_[T,d-T@piv])
def cuadro(cc,k,K,phi,v,br_,dy=-24):
    h=float(np.sin(np.radians(phi)));r=float(np.clip(phi/170.,0,1))
    m=float(suav((r-.22)/.56))
    tr=morf(K,m)
    J=np.array(cc['J'],float);Jf=J*(1-m)+K['piv']*m
    ladoA=np.clip(sum(poli(p_,3.2) for p_ in cc['rojos']),0,1)
    ladoB=np.clip(sum(poli(p_,3.0) for p_ in c['rojoB']),0,1)
    tr=enciende(tr,np.clip(ladoA*(1-m)+ladoB*m,0,1),K['fib'],v,.88-.2*m)
    fig=sobre(tr,K['piernas']).astype(np.float32)
    w=float(suav((phi-86)/8))
    a1=mov(G_['brazo'](cc,k,phi),tuple(Jf-J)) if w<.999 else 0
    a2=giro(K['br'],K['piv'],phi,destino=Jf) if w>.001 else 0
    arr=(a1*(1-w)+a2*w).astype(np.float32)
    so=cv2.GaussianBlur(mov(arr,(5+12*h,7+14*h))[...,3],(0,0),3+6*h)/255*(.34-.12*h)
    so=so*(1-poli([],6,[(Jf[0],Jf[1],30)]))
    f2=fig.copy();f2[...,:3]*=(1-so*(f2[...,3]/255))[...,None]
    o=junta(f2,arr)
    o=mov(o,(0,dy-br_*.55));o=o.copy();o[...,:3]=np.minimum(o[...,:3],o[...,3:])
    r_=fin(o)
    mat,mm=G_['colchoneta'](dy)
    e=1.08;Gm=[[e,0,(1-e)*278],[0,e,(1-e)*382]]
    s1=G_['sombra'](warp(mov(fig,(0,dy)),Gm)[...,3],(8,11),6,.42)
    s2=G_['sombra'](warp(mov(arr,(0,dy)),Gm)[...,3],(8+34*h,11+38*h),4+9*h,.42-.16*h)
    for s_ in (s1,s2):mat=mat.copy();mat[...,:3]*=(1-s_[...,3]/255*mm)[...,None]
    fg=warp(pre(r_).astype(np.float32),Gm);fg[...,:3]=np.minimum(fg[...,:3],fg[...,3:])
    return des(junta(mat,fg))
N=120
def plan(i):
    u=float(ciclo(i,N,(0,0),(.09,0),(.45,1),(.66,1),(.95,0)))
    resp=np.sin(2*np.pi*3*i/N)
    phi=176*u+1.8*resp*u+.6*np.sin(2*np.pi*4*i/N)*(1-u)
    return phi,float(min(1,.36+.6*u+.03*resp)),float(resp)
if __name__=='__main__':
    cc,k,K=prep()
    d=f'/tmp/d2_lib_{q}';os.makedirs(d,exist_ok=True)
    if sys.argv[2]=='pre':
        need=sorted({int(round(float(suav((np.clip(plan(i)[0]/170.,0,1)-.22)/.56))*50)) for i in range(N)})
        for j in need[int(sys.argv[3])::int(sys.argv[4])]:morf(K,j/50.)
        print('pre listo',len(need))
    elif sys.argv[2]=='foto':
        L=[]
        for p_ in map(float,sys.argv[3:]):L.append(cuadro(cc,k,K,p_,.36+.6*p_/176,0))
        guardar(np.stack(L),[500]*len(L),f'v/d2_lib_{q}.webp',95)
    else:
        for i in range(int(sys.argv[2]),int(sys.argv[3])):
            r=f'{d}/o{i}.npy'
            if not os.path.exists(r):
                phi,v,resp=plan(i);np.save(r,cuadro(cc,k,K,phi,v,resp))
        print('listo')
