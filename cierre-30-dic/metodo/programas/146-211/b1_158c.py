import sys;sys.argv=['x','no']
exec(open('/home/user/w/b1_158.py').read().replace("ARG=sys.argv[1];","ARG='no';").split("if ARG=='ver':")[0])
G=Image.new('RGB',(900*4,900))
for i,f in enumerate((0,.33,.66,1)):
    a=sale(escena(f,.4+.6*f));x=Image.fromarray(a).crop((250,180,430,360)).resize((900,900),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(900*i,0))
G.resize((2000,500)).save('v/b1_158c.jpg',quality=92)
