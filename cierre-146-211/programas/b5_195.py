"""195 cuadriceps de pie. python3 b5_195.py h|m [foto]
Perfil mirando a la derecha: mano lejana en la pared, pierna cercana doblada y la mano sostiene el tobillo."""
import sys
from b5_com import *
from pose import ciclo
S_='peso-muerto-rumano-a-una-pierna';WD='wall-drill-rodillas-altas-contra-la-pared'
C=dict(
 h=dict(suf='',i=0,wi=20,
  rojo=[(268,318),(348,318),(348,400),(322,422),(316,446),(306,468),(290,468),(282,440),(266,420)],piel=(248,432,272,470),tela=[(228,305),(348,296),(348,372),(325,406),(300,414),(292,404),(272,420),(232,414)],telaref=(246,335,270,390),
  legs=[(237,313),(324,297),(346,330),(346,398),(332,416),(314,430),(311,448),(305,463),(296,479),(294,492),(300,510),(302,560),(295,620),(335,652),(345,700),(200,700),(205,650),(240,600),(225,520),(224,420),(230,398),(232,330)],
  shin=[(297,466),(314,450),(336,449),(360,461),(390,472),(402,482),(400,497),(380,493),(350,491),(320,492),(297,491)],rk=(0,0,0),
  shoe=[(385,468),(397,460),(420,455),(464,465),(464,562),(420,564),(398,532),(383,496)],A=(296,476),B=(390,488),
  shorts=[(228,305),(348,296),(348,372),(325,406),(300,414),(292,404),(272,420),(228,414)],
  quad=[(237,345),(258,338),(276,356),(284,395),(283,440),(273,470),(256,468),(244,432),(237,390)],ang=82,
  mano=[(199,315),(219,326),(217,345),(211,357),(205,364),(204,378),(199,384),(193,389),(188,385),(186,372),(180,360),(181,345),(185,332),(192,321)],mw=(209,321),mt=(194,372),
  torso=[(228,38),(345,38),(350,150),(302,158),(296,175),(303,195),(312,213),(315,240),(308,272),(298,305),(293,335),(286,358),(250,346),(196,321),(200,300),(204,265),(206,235),(214,200),(233,172),(252,148),(240,122),(234,80)],
  ua=[(244,190),(248,175),(262,163),(286,161),(301,165),(322,178),(336,180),(362,178),(400,177),(402,224),(370,229),(340,229),(318,223),(300,219),(286,214),(272,212),(258,205),(248,197)],
  fore=[(376,181),(400,178),(425,180),(450,184.5),(466,185.5),(496,184),(502,176),(510,196),(475,211),(425,227),(392,228),(376,224)],rc=(22.5,6),
  hand=[(488,108),(522,108),(520,190),(508,204),(492,188),(488,150)],sh=(275,190),el=(385,209),wr=(502,191),cint=(240,345),gi=13,esc=1.0,
  puno=[(208.5,259.5),(210,258),(218,258),(228,256.5),(233.5,258.5),(237,265),(243,266),(250,269),(251,281),(244,283),(240,285),(235,288.5),(229,289.5),(224,288.5),(215,287.5),(211,284),(209.5,275),(209,268),(206.8,265.5)],pc=(224,273),pw=(245,275),pesc=1.18,
  cw=(285,310),K=(287,480),dx=-38,pared=500,suelo=680,logos=[]),
 m=dict(suf='-mujer',i=0,wi=60,
  rojo=[(262,345),(345,345),(345,400),(322,430),(316,470),(316,512),(292,512),(280,460),(262,400)],piel=(245,430,268,470),tela=[(255,295),(345,295),(345,382),(322,397),(255,400)],telaref=(262,340,284,370),
  tapa=[(236,296),(266,296),(266,398),(231,396),(228,360),(231,325)],
  legs=[(238,301),(270,298),(316,292),(342,330),(340,372),(330,388),(317,398),(312,408),(309,430),(305,460),(299,482),(296,497),(296,520),(298,560),(292,620),(330,650),(345,695),(195,695),(200,650),(238,610),(222,520),(230,430),(232,400),(232,397),(229,383),(228,355),(231,325)],
  shin=[(296,478),(326,480),(362,500),(392,515),(410,528),(402,548),(386,546),(352,530),(322,520),(294,514),(286,495)],rk=(297,496,18),
  shoe=[(400,520),(416,505),(442,498),(470,506),(470,600),(430,604),(408,570),(388,548),(395,532)],A=(297,496),B=(398,535),
  shorts=[(210,295),(345,285),(345,370),(320,396),(312,399.5),(272,399),(240,397),(212,396)],
  quad=[(232,335),(252,330),(268,350),(273,395),(272,445),(264,478),(250,474),(238,430),(232,385)],ang=82,
  mano=[(212,350),(231,357),(229,376),(224,392),(219,408),(214,422),(204,422),(197,411),(198,393),(203,378),(208,362)],mw=(222,353),mt=(209,408),
  torso=[(176,34),(322,34),(322,140),(292,150),(283,170),(290,192),(296,214),(304,232),(298,262),(292,290),(288,320),(282,350),(278,372),(182,345),(190,315),(205,296),(208,252),(186,246),(178,150),(190,60)],
  ua=[(241,182),(247,171),(257,165),(270,161),(288,163),(303,170),(319,177),(345,178),(398,179),(401,213),(372,220),(340,220),(310,219),(290,213),(270,210),(253,206),(243,196)],
  fore=[(380,173),(400,171),(430,175),(470,180),(496,179),(503,208),(480,213),(430,217),(382,218)],rc=(20,0),
  hand=[(486,112),(533,112),(533,180),(508,208),(488,207),(486,178)],sh=(268,184),el=(389,196),wr=(495,191),cint=(238,338),gi=13,esc=.93,
  puno=[(214.5,277.5),(216.5,272.5),(221,271),(238,269.5),(243.5,272.5),(249.5,279),(256,280),(263,281),(265,295),(256,298),(249,301.5),(242,303),(223,302.5),(218.5,299.5),(217,293),(216.5,285),(214,279)],pc=(233,287),pw=(258,289),pesc=1.02,
  cw=(287,302),K=(289,484),dx=-38,pared=500,suelo=690,logos=[(276,214,298,234)]))

def prepara(q):
    c=C[q];f=carga(S_+c['suf'],c['i'])
    f=sin_rojo(f,c['rojo'],c['piel'],c['tela'],c['telaref'])
    if 'tapa' in c:   # manos originales sobre el short: se rellena con tela
        v=f[...,:3].astype(int);m=((v[...,0]-v[...,2]>14)|(v.max(-1)>95))&(poli(c['tapa'],0)>.5)
        m=cv2.dilate(m.astype(np.uint8),np.ones((5,5)))&(poli(c['tapa'],0)>.5).astype(np.uint8)
        tr=f[c['telaref'][1]:c['telaref'][3],c['telaref'][0]:c['telaref'][2],:3].reshape(-1,3);base=np.median(tr,axis=0)
        ruido=cv2.GaussianBlur(np.random.default_rng(1).normal(size=(H,W)).astype(np.float32),(0,0),3)*8
        relleno=np.clip(base[None,None]+ruido[...,None],0,255)
        z=cv2.GaussianBlur(m.astype(np.float32),(0,0),.9)[...,None]
        f[...,:3]=(f[...,:3]*(1-z)+relleno*z).round().astype(np.uint8)
        dentro=poli(c['tapa'],.7)>.5;f[...,3]=np.where(dentro&(X<266),255*(poli(c['tapa'],.8)).clip(0,1),f[...,3]).astype(np.uint8)
    g=orilla.orilla(carga(WD+c['suf'],c['wi']));f=orilla.orilla(f)
    for b in c['logos']:quita_logo(g,b)
    a=g[...,3].astype(np.float32);g[...,3]=np.clip((a-50)*255/195,0,255).astype(np.uint8)
    p=pre(f);w=pre(g);k={}
    pie_=p.copy()
    # quad encendible
    sp=carga('sled-push'+c['suf'],0,False);pp=pre(sp);mp=poli(c['puno'],.6)
    ax=np.array(c['pw'],float)-np.array(c['pc'],float);ax/=np.linalg.norm(ax);s_=(X-c['pw'][0])*ax[0]+(Y-c['pw'][1])*ax[1]
    piel=((sp[...,0].astype(int)-sp[...,2]>18)|(s_>-14)).astype(np.uint8);piel=cv2.GaussianBlur(cv2.morphologyEx(piel,cv2.MORPH_CLOSE,np.ones((3,3))).astype(np.float32),(0,0),.6)
    k['puno']=pp*(mp*piel*np.clip((5-s_)/8,0,1))[...,None]
    k['quad']=poli(c['quad'],5);k['fib']=musculo.fibras((H,W),c['ang'],5,1.5,24)
    k['p']=p
    A_=np.array(c['A'],float);B_=np.array(c['B'],float);u_=(B_-A_)/np.linalg.norm(B_-A_);s_=(X-A_[0])*u_[0]+(Y-A_[1])*u_[1]
    k['shin']=espejo(capa(p,c['shin'],.6)*np.clip((s_-2)/20,0,1)[...,None]);k['shoe']=espejo(capa(p,c['shoe'],.6));k['mano']=espejo(capa(p,c['mano'],.6))
    k['torso']=capa(w,c['torso'],.7);k['brazo']=capa(w,c['ua']+[],.6)*1;k['brazo']=w*np.clip(poli(c['ua'],.6,[(*c['el'],14)])+poli(c['fore'],.6),0,1)[...,None];k['ua']=capa(w,c['ua'],.6,[(c['sh'][0]-4,c['sh'][1],18)])
    k['ua']=k['ua']*np.clip((c['el'][0]-X)/4+1,0,1)[...,None]
    cod=poli([],.6,[(c['el'][0],c['el'][1]-c['rc'][1],c['rc'][0])])
    k['ua']=sobre(w*cod[...,None],k['ua']);k['fore']=capa(w,c['fore'],.6)*np.clip((X-c['el'][0])/4+1,0,1)[...,None];k['fore']=sobre(w*poli([],.6,[(c['el'][0],c['el'][1]-c['rc'][1],c['rc'][0]-1)])[...,None],k['fore']);k['hand']=capa(w,c['hand'],.6)
    # pecho delantero donde nacia el brazo: se toma del pecho de abajo
    return c,k

def cuadro(c,k,d1,d2,br,v):
    esc=c['esc'];cint=np.array(c['cint'],float);cw=np.array(c['cw'],float);dv=cw-cint
    tor=rota(k['torso'],cint,c['gi'],dv,esc)
    S=rp(c['sh'],cint,c['gi'],dv,esc)
    K=np.array(c['K'],float);A=ex(c['A']);B=ex(c['B'])
    L0=np.linalg.norm(B-A);phi0=np.arctan2(A[1]-B[1],A[0]-B[0])
    phi=phi0+(np.radians(44)-phi0)*d1+np.radians(20)*d2;L=L0+(130-L0)*d1
    an=K+L*np.array((-np.cos(phi),-np.sin(phi)))
    # pierna doblada
    sh_=hueso(k['shin'],A,B,K,an)
    gir=np.degrees(phi-phi0)
    zap=rota(k['shoe'],B,-gir+22*d1,an-B)
    # piernas (con el cuadriceps encendido) en espejo
    legs=enciende2(capa(k['p'],c['legs'],.7),k['quad'],k['fib'],v,c['shorts']);legs=espejo(legs)
    # brazo lejano a la pared
    l1=np.linalg.norm(np.subtract(c['el'],c['sh']))*esc;l2=np.linalg.norm(np.subtract(c['wr'],c['el']))*esc
    S2=S+(8,-2);Ww=np.array((c['pared']-19*esc,S[1]+4))
    lejos=junta(hueso(k['brazo'],c['sh'],c['wr'],S2,Ww,esc),rota(k['hand'],c['wr'],0,Ww-np.array(c['wr'],float),esc))
    lejos=lejos*np.array((.84,.82,.82,1.),np.float32)
    # brazo cercano: de colgar al costado a sostener el tobillo
    ejet=(an-K)/np.linalg.norm(an-K);G=an-ejet*9
    W0=S+np.array((-8.,l1+l2-14))
    Wg=G+(S-G)/np.linalg.norm(S-G)*24
    for _ in range(3):
        Eg=ik(S,Wg,l1,l2*.93,1);fd=(G-Eg)/np.linalg.norm(G-Eg);Wg=G-fd*23
    mid=(W0+Wg)/2+np.array((-34.,6))
    Wr=(1-d1)**2*W0+2*d1*(1-d1)*mid+d1**2*Wg
    E=ik(S,Wr,l1,l2*.93,1)
    f_=(Wr-E)/np.linalg.norm(Wr-E)
    pc=np.array(c['pc'],float);pw=np.array(c['pw'],float);a0=np.degrees(np.arctan2(*(pw-pc)[::-1]));a1=np.degrees(np.arctan2(-f_[1],-f_[0]))
    CF=Wr+f_*23
    mano=rota(k['puno'],pc,a0-a1,CF-pc,c['pesc'])
    cerca=junta(hueso(k['fore'],c['el'],c['wr'],E,Wr+(Wr-E)*.02,esc*.93),mano,hueso(k['ua'],c['sh'],c['el'],S,E,esc))
    pa=pared(c['pared'],62,c['suelo'])
    o=junta(pa,lejos,tor,legs,sh_,zap)
    so=cv2.GaussianBlur(mov(cerca,(5,3))[...,3],(0,0),5)/255*.30*(o[...,3]/255)
    o[...,:3]*=(1-so[...,None])
    o=junta(o,cerca)
    o=mov(o,(c['dx'],0))
    return o

def go(q,foto=False):
    c,k=prepara(q);n=108
    if foto:
        L=[fin(cuadro(c,k,a,b,0,v),c['suelo']-30) for a,b,v in((0,0,.3),(.5,0,.4),(1,0,.6),(1,1,1.))]
        vista(L,f'v/b5_195{q}.jpg');return
    out=[];cache={}
    for i in range(n):
        d1=ciclo(i,n,(0,0),(.04,0),(.24,1),(.82,1),(.995,0));d2=ciclo(i,n,(0,0),(.27,0),(.46,1),(.70,1),(.85,0))
        br=np.sin(2*np.pi*i/n*3)*d2
        v=.3+.45*d1+.25*d2+.02*np.sin(2*np.pi*i/n*4)
        d1b=min(1,d1);d2b=d2+.035*br
        q=cuadro(c,k,round(float(d1b),4),round(float(d2b),4),br,round(float(min(v,1)),3))
        # respiracion minima del tronco (sube y baja menos de 1 px) para que ningun cuadro quede congelado
        r_=np.clip((c['cw'][1]-Y)/90,0,1).astype(np.float32);q=cv2.remap(q,X,(Y+.7*np.sin(2*np.pi*i/n*4)*r_).astype(np.float32),cv2.INTER_LINEAR)
        out.append(fin(q,c['suelo']-30))
    salva(out,'cuadriceps-de-pie'+c['suf'])
if __name__=='__main__':
    for q in sys.argv[1]:go(q,len(sys.argv)>2)
