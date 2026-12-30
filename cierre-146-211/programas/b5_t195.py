import sys,b5_195 as m, b5_com as C, b5_vz as V
q_=sys.argv[1];c,k=m.prepara(q_)
for d1,d2,v,n in((1,1,1,'a'),(0,0,.4,'b')):
    q=C.fin(m.cuadro(c,k,d1,d2,0,v),c['suelo']-30)
    V.amplia(q,[(130,80,290,260),(190,410,300,540),(150,260,320,440),(150,310,260,420)],f'v/b5_z_{n}.jpg',560)
