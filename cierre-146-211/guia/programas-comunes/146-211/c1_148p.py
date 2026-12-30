"""ver punos pronos prestados"""
import sys;sys.argv=['x','h','no']
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
out=[]
def f_(z):
    q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(des(z)));return q.convert('RGB')
p,b,ub=f.baja
out.append(f_(p).crop((int(b[0])-45,int(b[1])-45,int(b[0])+45,int(b[1])+45)).resize((450,450),0))
for p,b,ub in f.alta:
    out.append(f_(p).crop((int(b[0])-45,int(b[1])-45,int(b[0])+45,int(b[1])+45)).resize((450,450),0))
G=Image.new('RGB',(1350,450))
for i,o in enumerate(out):G.paste(o,(i*450,0))
G.save('v/c1_148p.jpg')
