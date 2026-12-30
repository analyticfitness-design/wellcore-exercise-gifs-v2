"""zoom de c1_165: python3 c1_165z.py salida k x0:y0:x1:y1 j..."""
import sys;B_=sys.argv[1:];sys.argv=['x','nada']
exec(open('/home/user/w/c1_165.py').read().split("if A[0]=='foto':")[0].replace("A=sys.argv[1:];","A=['z'];"))
out,k,c=B_[0],float(B_[1]),tuple(map(int,B_[2].split(':')));G=[]
for j in B_[3:]:
    q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(momento(int(j))));x=q.convert('RGB').crop(c);G.append(x.resize((int(x.width*k),int(x.height*k)),Image.BICUBIC))
n=min(3,len(G));S=Image.new('RGB',(G[0].width*n+6*n,(G[0].height+6)*((len(G)+n-1)//n)),(255,0,255))
for i,g in enumerate(G):S.paste(g,((G[0].width+6)*(i%n),(G[0].height+6)*(i//n)))
S.save(out,quality=95)
