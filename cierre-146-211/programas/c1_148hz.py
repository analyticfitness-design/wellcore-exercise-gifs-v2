"""zoom de c1_148h: python3 c1_148hz.py salida k x0:y0:x1:y1 x..."""
import sys;B=sys.argv[1:];sys.argv=['x','foto','0.5']
exec(open('/home/user/w/c1_148h.py').read().split("if A[0]=='foto':")[0].replace("A=sys.argv[1:]","A=['x']"))
out,k,caja=B[0],float(B[1]),tuple(map(int,B[2].split(':')));G=[]
for v in B[3:]:
    x=float(v);q=Image.new('RGBA',(W,H),(150,200,150,255));q.alpha_composite(Image.fromarray(fin(cuadro(x,nivel(x)))))
    c=q.convert('RGB').crop(caja);G.append(c.resize((int(c.width*k),int(c.height*k)),1))
n=min(3,len(G));S=Image.new('RGB',(G[0].width*n+4*n,(G[0].height+4)*((len(G)+n-1)//n)),(255,0,255))
for i,g in enumerate(G):S.paste(g,((G[0].width+4)*(i%n),(G[0].height+4)*(i//n)))
S.save(out,quality=93)
