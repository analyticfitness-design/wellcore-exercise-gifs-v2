# Guía rápida para armar una animación nueva (30-dic-2026)
Lee antes: `METODO-PARA-HACER-MAS.md` (nivel) y `24-CUADROS-Y-CUERPOS-ARMADOS.md`.

## De dónde sacar la figura
`catalogo/P0.jpg` a `P3.jpg`: las 790 portadas del banco, numeradas; `catalogo/indice.txt` da el nombre completo. Se busca ahí la pose más parecida del MISMO personaje y se baja con `bajar.sh nombre…` (queda en `g/`).

## Programas (carpeta de trabajo /home/user/w, copia en `programas/146-211/`)
- `hojas.py salida cols nombre…` seis momentos. `una.py salida cols ruta:cuadro…` cuadro grande con cuadrícula. `zz.py salida ruta:cuadro:x0:y0:x1:y1…` ampliación con cuadrícula de 10. `rev.py salida ruta…` 20 momentos y salto (menor a unas 2 veces).
- `pose.py`: `deforma(imagen premultiplicada, P, Q)` lleva cada punto P a Q y arrastra la imagen (la articulación queda natural si se ponen puntos a los dos lados del hueso y puntos fijos en lo que no se mueve). `gira`, `ciclo`, `pre`, `des`, `pol`.
- `fluir.py` y `../vfi.py` (RIFE): intermedios cuando hay varios cuadros buenos.
- `reparar.leer/verde/guardar/prender`, `musculo.encender`, `orilla.orilla` (borde limpio), `logo.py`.
- Ejemplos completos: `cuad.py` y `cuad2.py` (una pose que se mueve), `colgado.py` (cuerpo, pies de otra pose y equipo quieto), `zancada.py` (recorrido real con cinta de TRX nueva y paso parejo), `pie.py`.

## Reglas que ya costaron una vuelta
- 560×752, 24 por segundo (`[42,42,41]*(n//3)`), 3,5 a 5,5 s, vuelve al inicio sin salto. Fondo transparente. Nada tocado por el borde del cuadro: si la figura se sale, se reduce a 0,9.
- El músculo nunca se apaga del todo: de 0,3 a 1. El rojo no toca otra parte (muñeca, rótula).
- Pillow une cuadros idénticos: en las pausas va un vaivén mínimo (`.03*sin`).
- Logos fuera (short, top, camiseta, tenis). Nada blanco encerrado entre pelo, brazos o cintas.
- La mano agarra de verdad: dedos por delante de la barra. El equipo no se estira ni cambia de tamaño.
- Pieza de otra pose: igualar tono de piel con la mediana y cortar en tela negra, media o abdomen liso.
- Segunda revisión de otro agente siempre; suele encontrar equipo sin sentido y manos sueltas.
