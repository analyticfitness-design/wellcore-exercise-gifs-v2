"""curl de muneca inverso (hombre): agarre prono. Antebrazos quietos sobre los muslos; las manos (punos pronos del mismo
personaje, elevacion de talones sentado) suben y bajan con la barra.  python3 b4_mun.py ver q1,q2 | todo"""
import sys,os
from a1_mun import *
import b1_148 as F8
from PIL import Image
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
L=capas(147);bn=banco(147);K=L['K'];p=L['p']
# --- brazos sin la mano vieja
A=L['A'].copy();ARM=[((316,362),(.57,.82),13.,1.),((430,350),(.64,.77),11.,1.)]
for (P,u,t0,_) in ARM:
    u=np.array(u)/np.linalg.norm(u);t=(X-P[0])*u[0]+(Y-P[1])*u[1];s=(X-P[0])*(-u[1])+(Y-P[1])*u[0]
    zona=(np.abs(s)<40)&(t<70)&(t>-10)
    lim=t0+5-.03*s*s                        # punta redondeada
    A=np.where(zona,A*np.clip((lim-t)/3+.5,0,1),A)
# --- barra limpia donde estaban las manos
B0,B1=np.array((262,393.2+.137*18)),np.array((490,393.2-.137*210));ub=(B1-B0)/np.linalg.norm(B1-B0);nb=np.array((-ub[1],ub[0]))
s=(X-B0[0])*ub[0]+(Y-B0[1])*ub[1];v=(X-B0[0])*nb[0]+(Y-B0[1])*nb[1]
src=p*L['fo'][...,None]
V=np.arange(-12,12.5,.5);S=np.arange(92,130,2.)
gx=(B0[0]+S[None,:]*ub[0]+V[:,None]*nb[0]).astype(np.float32);gy=(B0[1]+S[None,:]*ub[1]+V[:,None]*nb[1]).astype(np.float32)
smp=np.median(cv2.remap(p.astype(np.float32),gx,gy,cv2.INTER_LINEAR),1)
cen=(smp[:,3]>128)&(smp[:,:3].max(-1)<200)
perfil=np.stack([np.interp(v,V,smp[:,c]) for c in range(4)],-1).astype(np.float32)
ancho=np.clip((6.3-np.abs(v-np.average(V[cen],weights=smp[cen,3])))/1.+.5,0,1)
perfil=perfil*ancho[...,None]
zm=np.zeros((H,W),np.float32)
for cx in (320,438):
    cy=393.2-.137*(cx-280);cv2.ellipse(zm,(int(cx),int(cy)),(34,27),-8,0,360,1.,-1)
zm=cv2.GaussianBlur(zm,(0,0),1.5)
dl=np.maximum(elip(H,W,K['dl']),tubo(H,W,K['ml'],K['rl']))
zm=zm*(1-dl)
far=(src*(1-zm[...,None])+perfil*zm[...,None]*((s>0)&(s<232))[...,None]).astype(np.float32)
# --- puno prono prestado
pz,bc,ubd=None,None,None
n,P,b,u_=F8.CF['h']['baja'];d0=F8.g_(n,0)
skin=cv2.morphologyEx(F8.piel(d0,20),cv2.MORPH_CLOSE,np.ones((3,3)))
pz=(d0*(F8.poli(P,.6)*np.clip(skin*1.2,0,1))[...,None]).astype(np.float32)
W0=np.array((302.,257.));c0=np.array(b,float)
def igual_color(z):
    """iguala el tono del puno al del antebrazo"""
    def media(q,m):
        d=des(q).astype(np.float32);k=(d[...,3]>230)&(d[...,0]-d[...,2]>30)&(d[...,0]-d[...,1]<90)&m;return d[k][:,:3].mean(0)
    ref=media(p,tubo(H,W,[(312,356),(324,372)],9)>.5);m0=media(z,np.ones((H,W),bool))
    g=1+(ref/np.maximum(m0,1)-1)*.75;d=des(z).astype(np.float32);d[...,:3]=np.clip(d[...,:3]*g,0,255);return pre(d.clip(0,255).astype(np.uint8)).astype(np.float32)
pz=igual_color(pz)
MAN=[((321.5,370.),-5.,1.12),((435.5,357.5),-6.,1.08)]     # muneca destino, giro, escala
def desliza(d):return np.float32([[1,0,d[0]],[0,1,d[1]]])
def mueve(z,d):
    r=np.clip(cv2.warpAffine(z,desliza(d),(W,H),flags=cv2.INTER_CUBIC),0,255);r[...,:3]=np.minimum(r[...,:3],r[...,3:]);return r
def puno(k,d):
    w,ang,esc=MAN[k];M=F8.afin(W0,0.,np.array(w),ang,esc,False)
    z=np.clip(cv2.warpAffine(pz,M,(W,H),flags=cv2.INTER_CUBIC),0,255).astype(np.float32)
    c=M@np.r_[c0,1.];e=(c-w)/np.linalg.norm(c-w)
    q=np.clip(((X-w[0])*e[0]+(Y-w[1])*e[1]+4)/22.,0,1);q=q*q*(3-2*q)
    u,v_=X.copy(),Y.copy()
    for _ in range(25):
        qq=cv2.remap(q.astype(np.float32),u.astype(np.float32),v_.astype(np.float32),cv2.INTER_LINEAR)
        u=u*.4+(X-d[0]*qq)*.6;v_=v_*.4+(Y-d[1]*qq)*.6
    r=np.clip(cv2.remap(z,u.astype(np.float32),v_.astype(np.float32),cv2.INTER_CUBIC),0,255);r[...,:3]=np.minimum(r[...,:3],r[...,3:]);return r
def pinta2(q):
    d=(1.-2.5*q,6.-14.*q)
    t=(encender(p/255.,[(L['mu'],fibras((H,W),60),.85)],.3+.65*q)*255).astype(np.float32);a=t*A[...,None]
    Bk=(encender(L['B']/255.,[(L['mu'],fibras((H,W),60),.85)],.3+.65*q)*255).astype(np.float32)
    o=sobre(Bk,bn);o=sobre(mueve(far,d),o);o=sobre(a,o)
    for k in (0,1):o=sobre(puno(k,d),o)
    return sobre(mueve(p*L['cer'][...,None],d),o)
def final(z,i=0):
    return orilla.orilla(des(cv2.warpAffine(z,np.float32([[.93,0,20],[0,.93,38]]),(560,752),flags=cv2.INTER_AREA)))
if __name__=='__main__':
    if sys.argv[1]=='ver':
        J=eval(sys.argv[2]);R=[]
        for q in J:
            im=Image.fromarray(final(pinta2(q)));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);R.append(bg.crop((200,260,500,460)).resize((900,600),3).convert('RGB'))
        g=Image.new('RGB',(900*len(R),600))
        for j,x in enumerate(R):g.paste(x,(900*j,0))
        g.save('v/b4_mun.png')
    else:
        PS=pasos(108,44,8);os.makedirs('/tmp/b4_mu',exist_ok=True);import time;T=time.time();G=[];V_={}
        for i in range(108):
            q=round(float(PS[i]),3);f=f'/tmp/b4_mu/{int(q*1000):04d}.npy'
            if not os.path.exists(f):
                if time.time()-T>48:print('falta, repetir',i);sys.exit()
                np.save(f,final(pinta2(q)))
            G.append(np.load(f))
        os.makedirs('rG',exist_ok=True);guardar(np.stack(G),[42,42,41]*36,'rG/curl-de-muneca-inverso-con-barra.webp',90);print('listo')
