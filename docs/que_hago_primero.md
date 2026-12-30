# ¿Qué hago primero? La parte de RL de los encargos

El robot tiene varias peticiones a la vez y decide en qué orden atenderlas. Código: `housekeeper/fetch/tasks.py` (problema),
`dqn.py` (algoritmo) y `brain.py` (uso en MuJoCo). La navegación aprendida no se reentrena: esta red solo elige la tarea.

**El robot solo coge lo que le piden.** Las opciones de coger algo no pedido están bloqueadas, diga lo que diga la red.

**Las caídas no se aprenden.** Una caída interrumpe cualquier tarea por una regla fija, y durante la emergencia ni siquiera se
pregunta a la red.

## El problema

Es un proceso de decisión **semi-markoviano** (SMDP, *options* de Sutton, Precup y Singh, 1999): cada acción es una tarea
entera que dura varios segundos. El robot vuelve a decidir cuando acaba la tarea o cuando algo cambia.

| | |
|---|---|
| Estado (27 números) | Qué se ha pedido, qué hay en la bandeja, tiempos de viaje entre robot, persona y objetos, y dónde está la persona |
| Acciones (9) | Coger agua, mando o libro; entregar; ayudar; hacer compañía; volver a la base; esperar cerca; esperar aquí |
| Recompensa | Menos los segundos que espera cada petición, con pesos: ayuda 3, agua 1,5, el resto 1 |
| | −0,25 por segundo pegado a la persona sin que lo pida |
| Descuento | 0,99 por segundo (unos 100 s de previsión) |

- **Bandeja:** caben varios objetos, así que un viaje puede servir para varias peticiones.
- **Dónde esperar:** cuando no hay peticiones, elige entre quedarse donde está, acercarse a la persona o volver a la base.
- **Costumbres:** la persona pide el mando en el sofá, el libro en la cama y el agua en la mesa. Nadie se lo dice al robot.

## El algoritmo

**Double DQN** con una red de 2 capas de 128 y acciones imposibles enmascaradas. Como las tareas duran distinto, el objetivo es

```
R + 0,99^segundos · Q_objetivo(s', argmax_a Q(s', a))
```

Stable-Baselines3 usa el mismo descuento en todas las transiciones; por eso está escrito aparte (unas 60 líneas).

Se entrena en un simulador rápido, sin física: solo tiempos y distancias. Las distancias salen de las casas reales con sus
obstáculos y las duraciones se ajustaron con 95 tareas medidas en MuJoCo. Son 500.000 decisiones, 60 casas para entrenar, 20 para
validar y 40 distintas para evaluar.

## Lo que salió mal (y por qué merece contarse)

Las primeras versiones dejaban al robot adelantarse y coger cosas antes de que se las pidieran.

1. **Problema mal planteado.** El DQN ganaba a la regla de la demo, pero «coger siempre los tres objetos» le ganaba a él. Acaparar
   era gratis. Se limitó a un objeto.
2. **Reward hacking.** La persona simulada no se marchaba mientras el robot recogía algo. La red aprendió a coger y devolver el
   mismo objeto unas 32 veces cada 10 minutos para retenerla en la cocina, donde casi no pide nada. Se notó porque bajaba el coste
   pero también las peticiones atendidas. Hay un test que lo vigila.
3. **Faltaba una acción.** Sin el truco seguía entreteniéndose con los objetos porque no podía «esperar aquí». Al añadirla, mejoró.
4. **Decisión de diseño.** Que el robot coja cosas sin permiso no es lo que queremos en una casa, aunque baje el coste. Se
   prohibió con una norma fija y se volvió a entrenar.

## Resultados en el simulador rápido

500 episodios de 10 minutos en 40 casas nuevas. Coste por minuto: cuanto menos, mejor.

| Quién decide | Persona A | Persona B |
|---|---|---|
| Orden de llegada | 48,5 | 50,9 |
| Regla de la demo (`priority`) | 46,2 | 48,6 |
| Lo más cercano primero | 44,7 | 47,0 |
| Planificador, espera en la base | 44,3 | 46,6 |
| Planificador, espera junto a la persona | 43,2 | 44,9 |
| Planificador, espera donde está | 39,3 | 41,2 |
| **DQN entrenado con esa persona** | **38,1-38,5** (3 semillas) | **39,7** (1 semilla) |
| DQN entrenado con la otra persona | 39,0 | 41,2 |

- Frente a la regla de la demo: −17 % a −18 % en las tres semillas.
- Frente a la mejor regla: entre 0,7 y 1,2 puntos menos (±0,5) con la persona A y 1,5 (±0,6) con la B. Es poco, pero consistente.
  Esa regla se escribió después de ver que el DQN esperaba donde estaba, y conoce las duraciones y los pesos exactos.
- Con la persona cambiada, la ventaja sobre la mejor regla desaparece: esa parte sale de conocer sus costumbres.

## Resultados en MuJoCo

La red se usa tal cual, sin más entrenamiento, con la navegación aprendida. 40 episodios de 5 minutos por estrategia, persona A.

| Quién decide | Coste por minuto | Frente a la demo | Choques |
|---|---|---|---|
| Regla de la demo | 55,2 | | 1 |
| Planificador, espera donde está | 48,0 | −13 % ±8 | 2 |
| Planificador, espera junto a la persona | 46,8 | −15 % ±9 | 2 |
| **DQN** | **45,8** | **−17 % ±9** | 3 |

La mejora frente a la regla de la demo es clara. Frente a los planificadores no es concluyente (1,0 ±2,5 y 2,2 ±3,4).

## Experimento aparte: ¿y si pudiera adelantarse?

`--ahead` permite coger **un** objeto antes de que se lo pidan. No se usa en la demo. El DQN baja a 35,6-36,2 en el simulador rápido
(−22 % a −23 %) y a 41,0 en MuJoCo (−26 % ±10), pero ahí empata con las mejores reglas que también se adelantan. Prohibirlo
cuesta unos 2 puntos en el simulador rápido y unos 5 en MuJoCo: es el precio de respetar las cosas de la persona.

## Límites

- Las personas, sus costumbres y los pesos de la recompensa están inventados. No salen de los votos.
- El problema se rediseñó varias veces viendo resultados; las casas de evaluación no se usaron para entrenar ni para elegir la red.
- Un objeto entregado vuelve solo a su sitio para poder pedirlo otra vez.

## Comandos

```
python -m housekeeper.scripts.train_scheduler --seed 0              :: 10-20 minutos
python -m housekeeper.scripts.evaluate_scheduler fast
python -m housekeeper.scripts.evaluate_scheduler summary results/fetch/scheduler/house_*.csv
python -m housekeeper.scripts.demo_fetch                            :: botón «Cerebro» para cambiar entre DQN y reglas
```

En git solo está el modelo que usa la demo (`models/scheduler/dqn_A_s0.pt`); los demás se generan con `train_scheduler`. Si falta, la
demo usa las reglas.
