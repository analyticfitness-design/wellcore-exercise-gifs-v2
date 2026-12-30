from PIL import Image
G=Image.new('RGB',(2400,840))
for i,k in enumerate((0,1,2)):
    x=Image.open(f'/home/user/w/v/b1_150k{k}.png').crop((230,300,430,510)).resize((800,840),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(800*i,0))
G.save('/home/user/w/v/b1_m150e.jpg',quality=92)
