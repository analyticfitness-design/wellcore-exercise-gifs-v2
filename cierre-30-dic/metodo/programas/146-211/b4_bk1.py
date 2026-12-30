exec(open('a3_piernas.py').read().split("if __name__")[0])
from PIL import Image,ImageDraw
out=[]
for q,T,A,boxx in (('h',(.88,62,170),dict(d=(42,24),e=(-26,57)),(160,430,260,520)),('m',(.84,80,160),dict(d=(56,42),e=(-9,80)),(170,400,270,490))):
    cu,mu,pi,K=capas(q,T)
    for i in (90,84,96):
        w=2*np.pi*i/120;x=.5+.5*np.sin(np.pi/2*np.cos(w));y=1-x;v=np.sin(w)
        tq=[a+(b-a)*x for a,b in zip(A['e'],A['d'])];tq[1]-=9*v;tq[0]+=4*v
        n1,_=pierna(mu,pi,K,*tq,(0,0))
        d=np.zeros(2);dk=gira([K['kn']],K['cad'],tq[0],*d)[0]-K['kn']
        a=gira(K['M']([K['c']['bm']]),K['cad'],tq[0],*d)[0];b=gira(K['M']([K['c']['bp']]),K['kn'],tq[1],*dk)[0];kn=K['kn']+dk
        im=Image.fromarray(des(n1));bg=Image.new('RGBA',im.size,(120,190,120,255));bg.alpha_composite(im);z=bg.crop(boxx).resize((600,540),3).convert('RGB');dr=ImageDraw.Draw(z)
        for P,c in ((a,(255,0,0)),(b,(0,0,255)),(kn,(255,255,0))):
            px=(P[0]-boxx[0])*6;py=(P[1]-boxx[1])*6;dr.ellipse((px-5,py-5,px+5,py+5),fill=c)
        dr.line([((a[0]-boxx[0])*6,(a[1]-boxx[1])*6),((b[0]-boxx[0])*6,(b[1]-boxx[1])*6)],fill=(255,0,255))
        out.append(z)
g=Image.new('RGB',(1800,1080))
for j,z in enumerate(out):g.paste(z,((j%3)*600,(j//3)*540))
g.save('v/b4_bk1.png')
