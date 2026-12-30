import sys;sys.argv=['x','no']
exec(open('/home/user/w/b1_158n.py').read().replace("import sys,os,time;A_=sys.argv[1];","import sys,os,time;A_='no';").split("if A_=='ver':")[0])
G=Image.new('RGB',(1000*3,800))
for i,f in enumerate((0,.5,1)):
    a=cuadro(f,.4+.6*f);x=Image.fromarray(a).crop((230,270,430,430)).resize((1000,800),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(1000*i,0))
G.resize((2000,533)).save('v/b1_158c.jpg',quality=93)
