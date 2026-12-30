import sys;A=['no'];sys.argv=['x','no']
exec(open('/home/user/w/b1_148n.py').read().replace("import sys;A=sys.argv[1:];","import sys;A=['no'];").split("if A[0]=='ver':")[0])
G=Image.new('RGB',(900*4,1000))
for i,x in enumerate((0,.4,.75,1)):
    a=fin(cuadro(x,.4+.6*x));H_={0:(150,200,390,400),1:(150,150,390,350),2:(150,100,390,300),3:(150,90,390,290)}[i]
    q=Image.new('RGBA',(960,800),(255,0,255,255));q.alpha_composite(Image.fromarray(a).crop(H_).resize((960,800),1));G.paste(q.convert('RGB').crop((30,0,930,800)),(900*i,0))
G.crop((0,0,3600,800)).resize((2400,533)).save('v/b1_148nz.jpg',quality=93)
