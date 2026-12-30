# hoja de 3 momentos ampliados sobre magenta (revision)
from PIL import Image
G=Image.new('RGB',(2520,1280))
for i,k in enumerate((0,2,4)):
    x=Image.open(f'/home/user/w/v/b1_165k{k}.png').crop((210,140,420,460)).resize((840,1280),1);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(840*i,0))
G.resize((1890,960)).save('/home/user/w/v/b1_m165e.jpg',quality=92)
