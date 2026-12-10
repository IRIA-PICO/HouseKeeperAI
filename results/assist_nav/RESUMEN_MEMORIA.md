# PPO asistencial con navegación neuronal (DAgger ronda 4): resumen para la memoria

Todas las evaluaciones: 200 episodios de 60 s, tarea completa, política determinista.
Semillas: 25000–25199 (selección de modelo, pasos 1–2), 26000–26199 (comparación final, paso 4),
30000–30039 (evaluación durante el entrenamiento). **Test final (40000+) sin usar.**
Los intervalos son bootstrap 95 % de la diferencia episodio a episodio (mismas semillas).
Detalle por episodio: `results/assist_nav/<tag>/*_episodes.json`; tablas: `comparison.csv`.

## Paso 1. Elección del PPO de partida (controlador programado, semillas 25000+)

| Modelo | Recompensa | Peticiones | Caídas | Choques (ep.) | Ofertas innecesarias |
|---|---|---|---|---|---|
| ppo01 100k | +6,85 | 92,4 % | 40/44 (1 ignorada) | 5 | 26 |
| ppo01 200k | +9,11 | 95,7 % | 43/44 | 2 | 0 |
| **ppo01 301k** | **+9,17** | 94,6 % | 42/43 | 3 | 0 |
| ppo01 401k | +8,74 | 93,8 % | 44/45 | 2 | 1 |
| ppo01 501k (final) | +8,33 | 90,1 % | 43/44 | 0 | 0 |
| nocurr01 501k | +9,08 | 92,0 % | 44/45 | 4 | 17 |
| nocurr01 301k | +8,10 | 91,8 % | 43/45 | 3 | 0 |

Criterio: meseta de rendimiento (200k–400k), no un máximo aislado; el final es algo peor (+0,83 de
recompensa a favor de 301k, IC [0,47; 1,20]). nocurr01 se descarta por ofertas innecesarias.
Una sola semilla de entrenamiento: es una observación, no una prueba.

## Paso 2. Modelo de partida con tres controladores (semillas 25000+)

| Controlador (lookahead) | Recompensa | Peticiones | Caídas | Resp. petición | Choques (ep.) |
|---|---|---|---|---|---|
| ScriptedController (0,4) | +9,17 | 94,6 % | 42/43 | 5,9 s | 3 |
| DAgger s2 ronda 4 (0,4) | +9,04 | 92,3 % | 43/44 | 5,9 s | 6 |
| DAgger + PPO (0,4) | +7,75 | 89,9 % | 44/45 | 7,8 s | 5 |

Comprobado en ejecución: `PolicyController` con lookahead 0,4 m (declarado en `controller.json`).

## Paso 3. Fine-tuning con navegación congelada

- Carpeta nueva `models/ppo_curriculum/ppo01_301k_dagger_r4/` (no sobrescribe nada).
- Parte de `ppo01/checkpoints/step_301056.zip`; +51.200 pasos (301.056 → 352.256); lr 5e-5 (original 3e-4).
- Etapa del curriculum 4/4 (tarea completa), misma recompensa (`AssistRewardWeights` por defecto, guardada en `config.json`).
- Navegación `dagger_s2_r4` solo en lectura: sha256 `e585e26…` idéntico antes y después.
- Evaluación periódica (40 ep., semillas 30000+): recompensa +10,46 → +10,16, rango +10,2 a +10,6 sin tendencia.
- `best_eval.zip` no se usa (criterio con 40 episodios, ruido). Modelo adaptado = `latest.zip`.

## Paso 4. Original (301k) frente a adaptado (352k) (semillas 26000+)

Con DAgger ronda 4:

| Métrica | Original | Adaptado |
|---|---|---|
| Recompensa | +9,20 | +9,34 |
| Peticiones atendidas | 168/172 (97,7 %) | 169/171 (98,8 %) |
| Caídas avisadas / total | 39/39 | 38/40 (2 abiertas al acabar, 0 ignoradas) |
| Respuesta petición / caída | 6,2 s / 2,8 s | 6,2 s / 2,4 s |
| Falsas alarmas | 0 | 0 |
| Ofertas innecesarias | 2 | 0 |
| Ofertas que no llegan | 128 | 104 |
| Choques por episodio | 0,030 (5 ep.) | 0,015 (3 ep.) |
| Contactos con persona | 6 pasos / 5 ep. | 3 pasos / 3 ep. |

Diferencia adaptado − original: recompensa +0,14 [−0,11; +0,38] (no significativa);
choques −0,015/ep [−0,035; 0,000] (límite); ofertas que no llegan −0,12/ep [−0,21; −0,04] (significativa).
Con ScriptedController el patrón es el mismo (recompensa +0,08 [−0,07; +0,24]).

Coste de usar navegación neuronal con el mismo PPO (DAgger − programado):
original −0,13 [−0,41; +0,12], adaptado −0,07 [−0,39; +0,21]: sin pérdida demostrable.

## Conclusiones

1. El PPO asistencial funciona con la navegación neuronal de Iria sin pérdida demostrable de rendimiento.
2. El fine-tuning (50k pasos, lr conservadora) no mejora de forma clara el rendimiento conjunto. La única
   mejora estadísticamente apoyada es menos ofertas de ayuda que no llegan; choques y caídas, no concluyente.
3. Limitaciones: una semilla de entrenamiento, un solo fine-tuning, margen pequeño (el PPO ya atendía ~97 %).
4. Pendiente: test final (40000+), una sola vez, con los modelos elegidos.

## Cambios de código (sin commit)

- `train_ppo_curriculum.py`: `--nav-lookahead` (parche de Iria), `--init-from`, `--extra-timesteps`,
  `--learning-rate`, `--eval-every`; config con hashes y pesos de recompensa.
- `housekeeper/rl/assist_evaluation.py` y `housekeeper/scripts/evaluate_assist.py`: evaluación común.
