# Motor para animar ejercicios
**Empieza por `docs/ejercicios-animados/METODO-PARA-HACER-MAS.md`:** qué camino escoger, los pasos y qué programa usar.
Python con numpy, scipy, opencv, numba y Pillow; Playwright para la hoja «Demostración». No toca la app. Primer ejercicio terminado: remo en TRX (29-dic-2026).

Para correrlo: copia esta carpeta a una de trabajo, pon ahí los PNG de `piezas-remo-trx/` y corre `python3 sacar.py`. Tarda cerca de un minuto y deja `cuadros/`, `remo-trx-app.webp` (560×752) y `remo-trx-maestro.webp` (1120×1504).
- `geo.py`: recorrido en metros, con correa de largo fijo. Solo muestra los números si se corre directo.
- `cabeza.py`: pone una cabeza nueva sobre el cuerpo aprobado, ajusta el cuello y no mueve el cuerpo. `cuerpo.png` ya trae la cabeza de Dann (29-dic-2026).
- `mallas.py`: dibuja una imagen deformada. Se corrigió un signo en el muestreo que pintaba una trama de puntos en toda la piel.
- `escena.py`: encuadre, cuerpo, reatas y hebilla. `sin_trama` quita el tejido de 2 píxeles que traen las imágenes generadas.
- `brazos.py`: el brazo sale de dos fotos, doblada y estirada, llevadas al mismo esqueleto y alineadas por puntos (`PARES`) y por contorno. Así pasa de una a otra sin doble imagen.
- `musculo.py`: enciende el músculo sobre la pieza en reposo.
- `remo.py`: arma cada cuadro de atrás hacia adelante, funde el hombro con el cuerpo y pone la sombra del brazo.
- `sacar.py`: 96 cuadros a 24 por segundo y los dos WebP, con Pillow.
- `comparar.py` y `reproductor/`: video «1 · El actual» y «2 · El nuevo» dentro de la hoja con el CSS real. Antes: poner la animación actual en `ref/remo-trx.webp`, correr `pagina.py` desde `rep/` (copia de `reproductor/`, con `video.cjs` en `rep/www/`) y servir `rep/www` en el puerto 8123.
- `barrido.py`: busca el anclaje y los ángulos. `recorte.py`: quita fondo blanco cuando la imagen no trae transparencia.

## Arreglar una animación que ya existe (29-dic-2026)
`reparar.py` corrige sin volver a dibujar: `placa` + `detras` devuelven la máquina que se borra, `sin_rojo` quita el rojo de donde no va y `prender` lo pone en el músculo correcto y lo hace viajar con el movimiento. `arreglos.py` guarda las zonas de cada ejercicio (bajar antes el WebP a `g/`, correr con `NUMBA_NUM_THREADS=1`; unos 10 segundos cada uno).
- Las zonas fijas se escogen a mano: si entra ropa negra o pelo, deja un fantasma.
- La zona del rojo no puede tocar las manos: las emborrona.
- Lo que se mueve y se borra (disco, cuerda, brazo de la máquina) todavía no se arregla bien con `gemelo`.
- Mirar siempre los 8 momentos de `r/<slug>.jpg` antes de dar una por buena.
