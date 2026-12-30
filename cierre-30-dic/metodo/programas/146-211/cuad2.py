"""206 movilidad de muñeca en cuadrupedia: el cuerpo se mece sobre las manos. python3 cuad2.py h|m"""
from cuad import *
D=dict(h=dict(ant=[[(158,362),(178,362),(172,410),(163,452),(146,456),(148,410)]],hd=[(128,510),(92,512),(160,494),(148,484),(128,466),(104,468),(116,462)],fj=[(324,492),(300,474),(370,480),(480,404),(480,470),(512,494),(420,456)],codo=(165,365),mu=(154,488),cad=(345,300),rod=(318,470)),
 m=dict(ant=[[(156,412),(176,412),(174,450),(164,492),(148,494),(150,450)]],hd=[(128,551),(92,552),(164,535),(150,528),(112,527),(84,527),(128,520)],fj=[(324,541),(300,522),(464,467),(524,535),(480,520),(400,530),(416,508)],codo=(164,412),mu=(157,530),cad=(345,340),rod=(318,522)))
def muneca(q):
    c,f=base(q);d_=D[q];p=pre(f);W=f.shape[1];n=108;o=[];mu,rod=np.array(d_['mu'],float),np.array(d_['rod'],float);hom=np.array(c['hom'][0],float)
    cu=c['cab']+c['col']+c['vie']+c['hom'];pe=c['pel'];an=[(164,394),(186,440),(148,440)] if q=='h' else [(164,439),(184,470),(140,500)]
    P=cu+pe+[d_['codo']]+an+d_['hd']+d_['fj']
    for i in range(n):
        d=ciclo(i,n,(0,0),(.36,1),(.52,1),(.90,-.35),(1,0))+.02*np.sin(6*np.pi*i/n)
        g_=np.radians(15*d);R_=np.array([[np.cos(g_),np.sin(g_)],[-np.sin(g_),np.cos(g_)]])   # gira hacia el frente (izquierda)
        nh=mu+R_@(hom-mu);dl=nh-hom
        ca=np.array(d_['cad'],float);L=np.linalg.norm(ca-rod);nx=ca[0]+dl[0]*.92;ny=rod[1]-np.sqrt(max(L**2-(nx-rod[0])**2,1));dc=np.array([nx,ny])-ca
        def cuerpo(t):x=np.clip((t[0]-hom[0])/(ca[0]-hom[0]),0,1);v=dl*(1-x)+dc*x;return (t[0]+v[0],t[1]+v[1])
        def brazo(t):t=np.array(t,float);return tuple(mu+R_@(t-mu))
        def muslo(t):x=np.clip((rod[1]-t[1])/(rod[1]-ca[1]),0,1);return (t[0]+dc[0]*x,t[1]+dc[1]*x)
        Q=[cuerpo(t) for t in cu]+[muslo(t) for t in pe]+[brazo(d_['codo'])]+[brazo(t) for t in an]+d_['hd']+d_['fj']
        g=luz(p,dict(c,mus=d_['ant']),.35+.6*max(d,0)+.1*max(-d,0),0);g=cv2.warpAffine(g,np.float32([[.9,0,38*W/560],[0,.9,38*W/560]]),(W,g.shape[0]),flags=cv2.INTER_AREA);t_=lambda L:[(x*.9+38,y*.9+38) for x,y in L];o.append(des(deforma(g,t_(P),t_(Q))))
    return np.stack(o),n
if __name__=='__main__':
    for q in sys.argv[1]:
        G,n=muneca(q);guardar(G,[42,42,41]*(n//3),f'r1/movilidad-de-muneca-en-cuadrupedia{"-mujer" if q=="m" else ""}.webp',90)
