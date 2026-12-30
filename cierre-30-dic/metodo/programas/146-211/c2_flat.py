import sys
from PIL import Image
# fuente sobre blanco, opaca, para leer contornos
im=Image.open('g/crunch-sentado-en-maquina-mujer.webp');im.seek(int(sys.argv[1]));x=im.convert('RGBA');q=Image.new('RGBA',x.size,(255,255,255,255));q.alpha_composite(x);q.save('v/c2_flat.png')
