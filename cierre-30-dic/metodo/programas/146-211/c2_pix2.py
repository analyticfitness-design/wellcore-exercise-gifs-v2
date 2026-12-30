from reparar import leer
F,D=leer('g/crunch-sentado-en-maquina-mujer.webp');G,_=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp')
for p in [(195,650),(185,640),(205,645),(180,655),(215,635),(190,662),(260,665),(255,650)]:
    x,y=p;print(p,'src',F[0,y,x].tolist(),F[16,y,x].tolist(),'t5',G[0,y,x].tolist(),G[31,y,x].tolist())
