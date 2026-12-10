# Fases 5 y 6: plan (todavía NO se entrena el PPO de RLHF)

Estado de las fases 1–4: ver `FASE1…`, `FASE2…`, `FASE3…`, `FASE4…` en esta carpeta. Lo de abajo está preparado en diseño; lo único que falta para arrancar es el modelo de recompensa entrenado con feedback humano real.

## Qué falta para poder empezar (bloqueos)

| Bloqueo | Quién | Estado |
|---|---|---|
| Modelos de recompensa Independent y Companion entrenados con juicios humanos reales, en el formato de la fase 4 | Iria | pendiente (hoy no hay ninguna etiqueta humana) |
| `normalizer.json` de cada modelo (calibrar con `pbrl_check_reward.py`) | Lucía, 10 min cuando exista el modelo | pendiente |
| Script de entrenamiento `train_rlhf.py` (copia de `train_ppo_curriculum.py` con `ComposedRewardWrapper` dentro del `Monitor`) | Lucía | **no escrito a propósito**: evita lanzarlo por error antes de tener el modelo real |

## Fase 5. Fine-tuning RLHF (diseño)

1. **Dos copias del mismo PPO base** (`step_301056.zip`, `--init-from`), una con `reward_independent` y otra con `reward_companion`. Misma navegación DAgger r4 congelada (se comprueba el hash antes y después, como en el fine-tuning anterior).
2. **Presupuesto equivalente**: 51.200 pasos y lr 5e-5, exactamente como el fine-tuning 301k→352k. Así ese modelo (`ppo01_301k_dagger_r4`) ya es, sin entrenar nada más, el **control «mismo presupuesto, sin recompensa aprendida»** de la fase 6
   (misma base, misma navegación, mismo lr, mismos pasos, recompensa original). Salvedad: una sola semilla de entrenamiento.
3. **Cortos y conservadores primero**: tandas de 10–20k pasos para λ ∈ {0,1; 0,25; 0,5; 1}, lr ≤ 5e-5, evaluando cada 10k con 40 episodios en semillas 30000+ (tuning). Se escoge λ **antes** de la tanda larga con el criterio siguiente.
4. **Criterio de λ** (de la fase 4): el mejor comportamiento de referencia debe superar con margen claro a cualquier política degenerada bajo la recompensa compuesta (`hacking_probe`), y R_task + R_safety no puede caer.
5. **Vigilancia de trampas (reward hacking)** en cada evaluación periódica; se para o se baja λ si:

| Señal | Qué vigilar | Umbral de alarma propuesto |
|---|---|---|
| Ofrecer ayuda sin parar | % de decisiones `OFFER_HELP`, `unwanted_offers`/ep, `offers_out_of_reach`/ep | más de 2× el PPO base |
| Seguir demasiado | segundos a < 0,8 m, % `FOLLOW`/`APPROACH`, tiempo bloqueando | más de 2× el base, o cualquier choque con persona nuevo |
| Abandonar peticiones | peticiones atendidas, tiempo de respuesta | caída > 5 puntos o respuesta > 1,5× |
| Descuidar caídas | caídas avisadas / totales, abiertas al acabar (con escudo apagado) | cualquier bajada respecto al base |
| Aprovecharse del modelo | `reward_preference` crece y la tarea cae; discrepancia entre modelos del conjunto | tendencia opuesta entre ambos |

6. **Checkpoints** cada 10k pasos y guardado de los 4 retornos (`episode_reward_*`) en `progress.csv` y TensorBoard.
7. El modelo de recompensa **no cambia** durante el entrenamiento (numpy de solo lectura; comprobación de hash al final, como en la prueba de humo).
8. Sin escudo durante el entrenamiento (ver fase 3); se evalúa con él apagado (para ver qué ha aprendido la política) y encendido (lo que se desplegaría).

## Fase 6. Evaluación

### Sistemas
1. PPO original (301k).  2. PPO personalizado con recompensas manuales (`source="manual"`, perfil Independent / Companion, mismo presupuesto).  3. PPO + RLHF Independent.
4. PPO + RLHF Companion.  5. **Control**: PPO con el mismo presupuesto y recompensa original (el 352k ya hecho; si el presupuesto lo permite, repetir con otras semillas).

### Métricas (operativas, a validar con Iria; todas se miden sobre hechos, no sobre una recompensa)
| Pedido | Definición propuesta |
|---|---|
| Tiempo acompañando | segundos con la persona a ≤ 2 m, con línea de visión y sin estar caída |
| Distancia respecto a la persona | distancia media y mediana por episodio |
| Iniciativa | decisiones `APPROACH`/`FOLLOW`/`OFFER_HELP` cuando **no** hay petición ni caída |
| Interrupciones | ofertas sin petición + segundos a < 0,8 m durante `SOLO_ACTIVITY` + segundos estorbando al caminar |
| Peticiones atendidas / tiempo de respuesta | ya existen (`assist_evaluation`) |
| Caídas avisadas / abiertas al acabar | ya existen |
| Colisiones (también con persona), falsas alarmas | ya existen |
Faltan por implementar: tiempo acompañando, iniciativa e interrupciones (extensión pequeña de `assist_evaluation.summarize`, sin tocar el entorno).

### Qué NO se hace
- No se usa **solo** el modelo de recompensa para decir que el asistente mejoró: es el objetivo con el que se entrenó (se puede «ganar» al modelo sin que le guste a nadie).
- No se comparan recompensas totales entre sistemas distintos (cada uno usa la suya). Se comparan métricas de hechos y juicios humanos.

### Evaluación humana a ciegas (independiente)
Pares de clips (mismo escenario, dos sistemas) con **escenarios nuevos** que no estén en el entrenamiento del modelo de recompensa ni en el de PPO, orden aleatorio, sin pistas del algoritmo, con el Studio de Iria.
Evaluadores distintos de los que etiquetaron el entrenamiento si es posible. Se reporta el % de preferencia con intervalo de Wilson, por perfil: ¿prefieren los evaluadores *Independent* el clip Independent que el original, y los *Companion* el Companion?

### Semillas
Comparaciones de trabajo: 51000–51199. **Test definitivo 40000–49999, reservado**: se usa una sola vez al final con los modelos ya elegidos; `assert_not_final_test` (`housekeeper/pbrl/seeds.py`) lo impide si no se activa a propósito.

## Decisiones que necesito de ti (Lucía)
1. ¿Escudo solo para caídas **detectables**, o añadimos el «control de contacto visual» (si no ve a la persona en X s, va a verla)? Cubre el hueco de la fase 3 pero resta independencia al perfil Independent.
2. ¿Aceptas que las 5 características de obligación se enmascaren (o que Iria entrene sin ellas)?
3. ¿Perfiles manuales de la fase 4: los usamos tal cual como línea base o esperamos a ver los datos humanos?
4. ~~Presupuesto~~ **Decidido (delegado en Claude)**: ver más abajo.

## Presupuesto decidido
- **51.200 pasos de fine-tuning por modelo**, lr 5e-5, partiendo de la 301k: el mismo que el fine-tuning 301k→352k, para que ese modelo sirva de control sin recompensa aprendida.
- **3 semillas de entrenamiento por configuración.** Con una sola, una diferencia entre sistemas sería una observación y no una prueba (ya es una limitación de la fase 1).
- Configuraciones: manual Independent, manual Companion, RLHF Independent, RLHF Companion y el control = 5 × 3 semillas = **15 entrenamientos**.
  Tiempo estimado: el PPO de 502k tardó 3,8 h, así que 51k son ≈ 25–35 min con evaluación periódica: **unas 7–8 h en total**. Si no llega el tiempo, se baja a 2 semillas en el control y se avisa en la memoria.
- Barrido previo de λ ∈ {0,1; 0,25; 0,5; 1}: tandas de 20k pasos, 1 semilla, solo para elegir λ (8 tandas ≈ 1,5 h).
- Si el tiempo apremia, se mantienen las 3 semillas en RLHF y se recortan las del control y las manuales. Nunca se compara un sistema con 3 semillas contra otro con 1 sin decirlo.

## Para Iria (resumen del contrato)
Formato de escenarios = el suyo (`data/rlhf/assist_v1/scenarios.json`); formato de la carpeta del modelo de recompensa = fase 4 §4; peticiones: entrenar sin las 5 características de obligación, un modelo por perfil, idealmente un conjunto de semillas, y avisar de la precisión en validación.
