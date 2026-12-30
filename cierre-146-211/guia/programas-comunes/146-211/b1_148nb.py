import sys;sys.argv=['x','no']
exec(open('/home/user/w/b1_148n.py').read().replace("import sys;A=sys.argv[1:];","import sys;A=['no'];").split("if A[0]=='ver':")[0])
G=Image.new('RGB',(1200,600))
for i,p in enumerate((BASE,S12)):
    q=Image.new('RGBA',(600,600),(255,0,255,255));q.alpha_composite(Image.fromarray(des(p)).crop((260,220,360,320)).resize((600,600),0));G.paste(q.convert('RGB'),(600*i,0))
G.save('v/b1_148nb.jpg')
