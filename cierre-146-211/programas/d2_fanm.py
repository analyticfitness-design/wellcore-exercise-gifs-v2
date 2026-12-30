import sys,numpy as np
from b5_com import *
import d2_fm as F
from d2_fan import *
def cfg():
    base,_,_,_=F.figura()
    f,g=F.fuentes()
    def brazos(hombro,muneca):
        _,brazo,ante,_=partes(f,g,hombro,muneca)
        return [F.lejana_en(ante,muneca),brazo,ante]
    return dict(base=base,brazos=brazos,motas=[(260,211,4)],hombro=F.SH,muneca=(403,372),T=(36,7),K=(24,5),escala=(1.12,280,640),
      fijos=[(215,566),(180,545),(150,528),(110,505),(88,470),(120,470),(402,562),(400,602),(440,590),(478,606),(60,60),(500,60),(60,300),(520,300),(60,700),(520,700),(280,720),(280,20)],
      cadera=[(222,420),(260,385),(258,355),(305,355),(285,440),(225,452),(305,405)],
      tronco=[(295,318),(248,310),(312,265),(245,250),(285,215),(280,180),(300,130),(265,95),(215,135),(205,230),(215,290),(330,240)],
      rodilla=[(422,390),(443,398),(395,378),(392,424),(425,375)],
      muslo_atras=[(245,502),(215,500),(270,505)],
      muslo_adelante=[(350,378),(350,430)],
      canilla=[(404,480),(432,478)],
      rojo=[([(268,446),(281,456),(278,484),(266,514),(250,540),(238,552),(243,528),(252,496),(259,466)],[.9,.9,.75,.55,.3,.2,.35,.6,.8],4),
            ([(296,364),(304,369),(305,380),(299,393),(290,405),(280,413),(281,403),(287,388),(290,374)],[1]*9,3.5)])
def partes(f,g,hombro,muneca):
    import cv2
    l1=float(np.hypot(F.EL[0]-F.SH[0],F.EL[1]-F.SH[1]))
    codo=F.ik(hombro,muneca,l1,100.,1)
    brazo=F.mv(F.corta(f,F.UAF,.8),F.sim(F.SH,F.EL,hombro,tuple(codo)))
    ante=F.mv(_antefuente(g,brazo),F.sim(F.EM,F.WM,tuple(codo),muneca))
    return None,brazo,ante,codo
_Q=None
def _antefuente(g,brazo):
    global _Q
    if _Q is None:
        import cv2
        q=F.corta(g,F.ANTM,.8,[(F.EM[0],F.EM[1],13)])
        u=des(q).astype(np.float32)
        reloj=poli([(340,411),(373,417),(371,432),(340,426)],.6)
        tela=cv2.dilate(((u[...,:3].max(-1)<62)&(reloj<.5)&(u[...,3]>5)).astype(np.uint8),np.ones((3,3)))
        u[...,3]*=1-cv2.GaussianBlur(tela.astype(np.float32),(0,0),.7)*(1-reloj)
        def med(z):
            x=des(z);m=(x[...,3]>250)&(x[...,0]>80)&(x[...,0].astype(int)-x[...,2]>30);return np.median(x[m][:,:3],0)
        k=np.clip(med(brazo)/med(pre(u.round().astype(np.uint8)).astype(np.float32)),.75,1.15)
        u[...,:3]=np.where(((reloj>.5)&(u[...,:3].max(-1)<80))[...,None],u[...,:3],np.clip(u[...,:3]*k,0,255))
        _Q=pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
    return _Q
if __name__=='__main__':
    c=cfg()
    corre(c,'/tmp/d2_fm',[int(a) for a in sys.argv[1:]])
