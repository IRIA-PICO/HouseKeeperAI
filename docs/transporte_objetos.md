# Transporte de objetos (extensión opcional)

La persona pide la botella de agua, el mando o el libro; el robot va a por él, lo lleva en la bandeja y se lo entrega.
Código en `housekeeper/fetch/`. No modifica ningún archivo anterior.

## Cómo probarlo

```bat
python -m housekeeper.scripts.demo_fetch                    :: una ventana con la casa, los bocadillos y los botones
python -m housekeeper.scripts.demo_fetch --auto             :: la persona también pide cosas sola
python -m housekeeper.scripts.demo_fetch --assistant ppo    :: entre misiones decide el PPO asistencial (301k)
python -m housekeeper.scripts.demo_fetch --video fall       :: vídeo; también --video delivery y --video brain
```

## Qué es aprendido y qué no

| Parte | Cómo funciona |
|---|---|
| Conducción | **Aprendida**: DAgger s2 ronda 4, lookahead 0,4 m, sin reentrenar |
| Ruta | A*, el mismo de `AssistEnv` |
| Orden de los pasos | Programado: `IDLE → GO_TO_OBJECT → PICK_UP → GO_TO_PERSON → DELIVER → COMPLETED` |
| Recogida y entrega | **Abstractas**: el objeto pasa a la bandeja al llegar. No hay brazo ni manipulación aprendida |
| Objetos y bandeja | Solo dibujados. No están en el modelo de MuJoCo porque el LiDAR vería cualquier pieza nueva |

## Peticiones

`FETCH_OBJECT` (con `WATER`, `REMOTE` o `BOOK`), `HELP`, `COMPANY` y `EMERGENCY`. Estados: `PENDING`, `IN_PROGRESS`,
`COMPLETED`, `INTERRUPTED`. `HELP` y `EMERGENCY` son los estados `ASKING_HELP` y `FALLEN` que la persona ya tenía.

Prioridad con las reglas: caída > ayuda > encargo > compañía > asistente. Una petición de ayuda pausa el encargo, salvo en los
2 segundos de la entrega. En la ventana, el orden lo decide por defecto la red aprendida (ver `que_hago_primero.md`), pero la caída
sigue siendo siempre lo primero.

## Caídas

- Por defecto el aviso llega al instante, como con una **pulsera de caídas simulada**, esté donde esté el robot.
- El robot deja lo que hace, va hasta la persona, pide ayuda y se queda con ella. Llega una cuidadora (solo dibujada), la persona se
  levanta y el robot retoma el encargo. **La llamada es simulada.**
- `--fall-detection sight` usa solo lo que el robot ve, como `SafetyShield`: línea de visión y menos de 4 m.

## Evaluación

`python -m housekeeper.scripts.evaluate_fetch summary results/fetch/eval/*.csv`. Semillas 8.000.000 en adelante. Objetos,
obstáculos y persona al azar, un encargo por episodio, con las reglas (no con la red).

| Escenario | Entregas | Tiempo medio (máx.) | Distancia media | Choques |
|---|---|---|---|---|
| Normal | 30/30 | 62,7 s (102,4) | 23,4 m | 0 |
| La persona cambia de sitio durante el transporte | 20/20 | 62,9 s (104,4) | 23,2 m | 0 |
| Caída, el robot solo sabe lo que ve | 25/25 | 66,9 s (167,5) | 22,2 m | 2 |
| Caída, con aviso inmediato | 25/25 | 73,9 s (167,5) | 24,6 m | 2 |

- En cada escenario de caída hubo 23 caídas antes de acabar el encargo. Las 23 se avisaron y las 23 entregas se completaron después.
- De la caída al aviso pasan 4,7 s de media con la pulsera y 10,2 s sin ella.
- Los tiempos incluyen las veces que el robot para a ayudar a la persona.
- Los 2 choques son los mismos en ambos escenarios: la persona se cae encima del robot.
- Si la persona le corta el paso, el robot espera y pregunta «¿Me dejas pasar?».

Son pocas muestras y un solo modelo de navegación: 25/25 no significa que nunca falle.
