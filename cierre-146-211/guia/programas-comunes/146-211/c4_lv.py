from PIL import Image
G=Image.new('RGB',(330*5,330),(150,200,150))
for j in range(5):
    x=Image.open(f'v/c4_libro_{j}.png').convert('RGBA').crop((200,240,530,570));G.paste(x,(330*j,0),x)
G.save('v/c4_libro1.jpg',quality=93)
