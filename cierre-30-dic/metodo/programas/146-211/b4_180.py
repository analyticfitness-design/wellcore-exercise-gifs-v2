# 180 crunch oblicuo en TRX (hombre): muslo y pierna se funden en la rodilla, sin disco pegado
import sys,numpy as np,cv2,os,time
_a=sys.argv[1:];R_=float(os.environ.get('RR','25'))
exec(open('a3_180.py').read().split("if __name__=='__main__':")[0])
import orilla
from reparar import guardar
def funde(T,S,k0,r,f=11.):
    """T muslo encima de S pierna; cerca de la rodilla el borde del muslo se desvanece donde hay pierna detras"""
    H,W=T.shape[:2];Y,X=np.mgrid[:H,:W].astype(np.float32)
    a=T[...,3]/255;dentro=cv2.distanceTransform((a>.5).astype(np.uint8),cv2.DIST_L2,5);w=np.clip(dentro/f,0,1);w=w*w*(3-2*w)
    cerca=np.clip((r*2.1-np.hypot(X-k0[0],Y-k0[1]))/10,0,1);s=cv2.GaussianBlur(S[...,3]/255,(0,0),1.5);s=np.clip((s-.15)/.7,0,1)
    wf=1-(1-w)*s*cerca;o=sobre(T*wf[...,None],S);A=np.maximum(np.maximum(o[...,3],S[...,3]),T[...,3]);return (np.dstack([o[...,:3]/np.maximum(o[...,3:],1e-3)*A[...,None],A])).astype(np.float32)
s=open('a3_180.py').read();a=s.index('def hacer(');b=s.index("if __name__=='__main__':");h=s[a:b]
h=h.replace("return t,s,gira([a0,t0],K0,gs,*dk)","return t,s,gira([a0,t0],K0,gs,*dk),np.array(K0)+dk")
h=h.replace("t1,s1,p1=pierna(sep);t0_,s0,p0=pierna((0,0))","t1,s1,p1,k1=pierna(sep);t0_,s0,p0,k0_=pierna((0,0))")
h=h.replace("sobre(sobre(t1,s1)*osc,d0)","sobre(funde(t1,s1,k1,r*k)*osc,d0)").replace("sobre(f1,sobre(d1,sobre(t0_,s0)))","sobre(f1,sobre(d1,funde(t0_,s0,k0_,r*k)))")
h=h.replace("""    for i in ([0,12,20,28,54] if foto else range(n)):
""","""    t0x=time.time();os.makedirs('/tmp/b4_180',exist_ok=True)
    for i in ([0,12,20,30,54] if foto else range(n)):
        if not foto and os.path.exists(f'/tmp/b4_180/{i}.npy'):continue
        if time.time()-t0x>42:break
""")
h=h.replace("        o.append(r_)\n    print(p0,LC);sale(o,len(o) if foto else n,nom,foto)","""        if foto:o.append(r_)
        else:np.save(f'/tmp/b4_180/{i}.npy',orilla.orilla(des(r_)))
    if foto:return o
    m_=len(os.listdir('/tmp/b4_180'));print(m_)
    if m_==n:guardar(np.stack([np.load(f'/tmp/b4_180/{i}.npy') for i in range(n)]),[42,42,41]*(n//3),'rG/'+nom+'.webp',90)""")
h=h.replace("z=x if lej is None else 0","z=x if lej is None else 0;rr=25+7*float(np.clip((x-.04)/.3,0,1));mu,pi,_=dos(leg,c,rr,T)")
exec(h)
o=hacer('h',bool(_a),'crunch-oblicuo-en-trx',(.82,10,140),[(0,(16,-4,-56,12,-10)),(.45,(12,-14,0,-10,-3)),(1,(-34,-18,82,-2,8))],(400,-900),(-22,5),R_,(393,420))
if _a:
    from PIL import Image
    G=Image.new('RGB',(5*900,700),(150,200,150))
    crops=[(330,370,450,465),(250,390,370,485),(215,400,335,495),(170,400,290,495),(140,390,260,485)]
    for j,x in enumerate(o):
        q=Image.new('RGBA',(560,752),(150,200,150,255));q.alpha_composite(Image.fromarray(orilla.orilla(des(x))));q.save(f'v/b4_180f{j}.png')
