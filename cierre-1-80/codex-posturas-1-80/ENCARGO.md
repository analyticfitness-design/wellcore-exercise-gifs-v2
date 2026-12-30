# Encargo para Codex: posturas del grupo 1-80 (20 ejercicios)

Pedido de Dani (30-dic): «Todo lo que necesites hacer por códex hazlo». La prueba con tres ejercicios sirvió con 5 posturas.
Codex solo dibuja posturas; quien anima las recorta, las pasa a 24 cuadros por segundo, pinta el rojo del músculo y las revisa.

- Orden, archivo de salida y notas: `LISTA.md`. Tandas de máximo 7, una por ventana de 5 horas, máximo dos tareas a la vez.
- Identidad: Silvia en `silvia/`; Dann (solo 078-hombre) en `dann/`.

## Por ejercicio (image_gen en modo edición)
1. `equipo-base.png`: de `pose1-base.png`, quitar la persona y lo que se mueve (última columna de LISTA.md). Si no hay equipo quieto, saltar.
2. Postura 1: base `pose1-base.png`, referencias de identidad y `equipo-base.png`.
3. Posturas 2 a 5: base `poseN-base.png`, identidad y la postura 1 aprobada.
4. Salida: `<carpeta>/salida/pose1.png` a `pose5.png` (1024×1536). Máximo dos intentos por imagen.

## Prompt base
> Edit the first image. Replace the person with the one shown in the reference images, keeping EXACTLY the same pose, joint positions, camera angle, framing and equipment in the same place and size. Hands grip at exactly the same points. Do not redraw or resize the equipment or plates between poses; only the person and what the person moves changes. Same satin 3D-render finish and soft studio light as the references; athletic and muscular with visible definition. Remove all red muscle highlighting. Flat solid #00FF00 background, no floor, shadow, text or logo. Anatomically correct hands and feet. Output 1024x1536 PNG.
- Silvia: long black high ponytail (identical in all five poses), black cross-back sports top, tight black short shorts, black ankle socks, white and grey sneakers, small ankle tattoo, black wristwatch on the LEFT wrist.
- Dann: short dark hair, trimmed beard, black tank top, black shorts, black sneakers, no wristwatch.

## Criterios
El mismo personaje en las cinco; el equipo coincide al superponer; manos y pies bien formados; sin rojo, texto ni sombra.
