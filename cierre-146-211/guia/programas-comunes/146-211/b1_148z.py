import sys;sys.argv=['x',sys.argv[1],'no']+sys.argv[2:]
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
J=eval(sys.argv[3]) if len(sys.argv)>3 else [0,8,13,15,18,24]
S=[]
for i in J:
    a=des(f.cuadro(i,.34+.6*i/24));B=f.f(i)[0];C_=f.f(i)[2]
    for P in (B,C_):
        x=Image.fromarray(a).crop((int(P[0])-40,int(P[1])-35,int(P[0])+40,int(P[1])+35)).resize((400,350),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(400*len(J),700))
for j,q in enumerate(S):G.paste(q,(400*(j//2),350*(j%2)))
G.save('/home/user/w/v/b1_148z.jpg',quality=92)
