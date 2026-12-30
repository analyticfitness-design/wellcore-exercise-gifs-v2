# avance.py "texto estado" numero... : cambia solo filas de 146 a 211
import sys,csv,io
p='/mnt/project-files/ejercicios-animados/metodo/AVANCE.csv';t=open(p,encoding='utf-8-sig',newline='').read();r=list(csv.reader(io.StringIO(t)));N=set(sys.argv[2:]);k=0
for x in r[1:]:
    if x[0] in N and int(x[0])>=146 and not x[4].startswith('Ya estaba'):x[4]=sys.argv[1];k+=1
o=io.StringIO();csv.writer(o,lineterminator='\r\n' if '\r\n' in t else '\n').writerows(r);open(p,'w',encoding='utf-8-sig',newline='').write(o.getvalue());print(k,'filas')
