# Cómo entregar cada animación de los 211
Tres equipos: números 1 a 80, 81 a 145 y 146 a 211. Son 287 animaciones: 110, 70 y 107.

1. Nombre exacto: `metodo/ejercicios-211.json`, campo `archivos`. Qué versión hacer: `falta_en`. Si termina en `.gif`, van `.gif` y `.webp`; si termina en `.webp`, solo ese.
2. Un ejercicio completo antes de pasar al siguiente. Primero los que cierran pareja.
3. Archivos en una rama propia del banco (`wellcore-exercise-gifs-v2`), un pull request por tanda.
4. Antes de avisar, pasar la revisión de archivos (el guion necesita `database/data/ejercicios-211.json`: se corre desde la rama `claude/tandas-211` de wellcore-laravel):
   `python3 scripts/ejercicios/revisar-tanda.py <copia del banco> --rama origin/<rama> <nombre>…`
   «FALLA» no se entrega. «MIRAR» se abre y se decide. No reemplaza las dos revisiones a ojo.
5. Anotar en su propio archivo de esta carpeta, y solo en ese: `1-80.csv`, `81-145.csv` o `146-211.csv`.
   Columnas: `archivo,estado,rama,reviso,nota`. Estado: `hecha` (una revisión) o `revisada` (dos). `reviso` dice quién hizo la segunda, que no puede ser quien la hizo.
6. Avisar al hilo «Integrar ejercicios nuevos en los constructores» por tanda, no por archivo.

`../CUENTA-211.csv` es la cuenta única. Sale sola de estos archivos: no se escribe a mano.
