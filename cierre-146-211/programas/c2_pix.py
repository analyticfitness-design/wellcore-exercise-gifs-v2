from reparar import leer
F,D=leer('t5/crunch-abdominal-en-maquina-total-mujer.webp')
for i in (31,):
    for x in (228,300,306,312,330):
        for y in (475,500,540,590):
            print(x,y,F[i,y,x].tolist(),end=' | ')
        print()
# tiempos acumulados
t=0;acc=[]
for d in D: acc.append(t); t+=d
print([int(round(a/1000*24)) for a in acc])
