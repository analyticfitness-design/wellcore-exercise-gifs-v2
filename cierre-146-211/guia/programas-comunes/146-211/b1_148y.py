import sys;J=eval(sys.argv[2]);sys.argv=['x',sys.argv[1],'no']
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
S=[]
for i in J:
    a=des(f.cuadro(i,.34+.6*i/24))
    for k in (0,2):
        P=f.f(i)[k]
        x=Image.fromarray(a).crop((int(P[0])-45,int(P[1])-40,int(P[0])+45,int(P[1])+55)).resize((450,475),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(450*len(J),950))
for j,q in enumerate(S):G.paste(q,(450*(j//2),475*(j%2)))
G.save('/home/user/w/v/b1_148y.jpg',quality=92)
