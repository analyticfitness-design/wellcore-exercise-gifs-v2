import sys;J=eval(sys.argv[2]);sys.argv=['x',sys.argv[1],'no']
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
K_=int(__import__("os").environ.get("K_","2"));S=[];T=[]
for i in J:
    a=des(f.cuadro(i,.34+.6*i/(f.C['n']-1)))
    P=f.f(i)[int(sys.argv0) if False else K_]
    for src,L in ((a,S),(des(f.F[i]),T)):
        x=Image.fromarray(src).crop((int(P[0])-40,int(P[1])-50,int(P[0])+50,int(P[1])+40)).resize((540,540),0);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);L.append(q.convert('RGB'))
G=Image.new('RGB',(540*len(J),1080))
for j in range(len(J)):G.paste(S[j],(540*j,0));G.paste(T[j],(540*j,540))
G.save('/home/user/w/v/b1_148x.jpg',quality=92)
