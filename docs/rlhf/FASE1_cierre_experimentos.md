# Fase 1. Cierre de los experimentos previos al RLHF

Qué se hizo con el PPO asistencial antes de empezar las preferencias, qué modelos quedan como base y qué se puede (y no se puede)
afirmar. Las cifras salen de `results/assist_nav/RESUMEN_MEMORIA.md` y de los `comparison.csv` de esa carpeta; aquí no se
recalcula nada, se ordena y se fija el lenguaje.

## 1. Decisiones que quedan cerradas

| Pieza | Decisión | Dónde |
|---|---|---|
| Política asistencial base para RLHF | **PPO `ppo01`, checkpoint 301.056 pasos** (la «301k») | `models/ppo_curriculum/ppo01/checkpoints/step_301056.zip` |
| Navegación | **DAgger s2, ronda 4**, congelada, `PolicyController` con lookahead 0,4 m | `models/nav/dagger_s2_r4/final_model.zip` |
| Modelo adaptado | **Se conserva** el PPO afinado con esa navegación (352.256 pasos). No es la base de RLHF | `models/ppo_curriculum/ppo01_301k_dagger_r4/latest.zip` |
| Recompensa original | Se deja de usar para entrenar. Sigue existiendo: es la R_safety + R_task de la recompensa compuesta (fase 4) | `housekeeper/envs/rewards.py` |

Hashes (SHA-256), para poder demostrar en la memoria qué modelo se usó:

| Archivo | SHA-256 |
|---|---|
| `ppo01/checkpoints/step_301056.zip` (base RLHF) | `1e7092fb01e750c5e342ea323c8307a98887b50a36539526ba4f99e2291681d8` |
| `ppo01_301k_dagger_r4/latest.zip` (adaptado, 352k) | `0f550dc730424f060dccd42faff954a365eb6d679d53da7ecbb3c4ec6127aec7` |
| `ppo01_301k_dagger_r4/checkpoints/step_352256.zip` (misma etapa de entrenamiento) | `62d79b8f5f8f0e976c310aa6088da2aaef0f6b6aef31c2fa4f0f2afe7e7378d2` |
| `nav/dagger_s2_r4/final_model.zip` | `e585e26414cee1d28e702e696ddcb0e30b3f50f0a36df544568b68e4992df443` |

El `latest.zip` y el `step_352256.zip` tienen hash distinto aunque `state.json` marca 352.256 pasos en ambos. El modelo que se
evaluó es `latest.zip`. No se ha comprobado byte a byte que los pesos sean idénticos; si se necesita, comparar los tensores y no el zip.

## 2. Qué experimentos hay

### 2.1 PPO original (alto nivel, `AssistEnv`)

- **`ppo01`**: PPO con curriculum de 4 etapas, ~502k decisiones, 1 semilla de entrenamiento. Las etapas 1–3 se superaron en unas 39k decisiones.
  Checkpoints cada ~100k (`models/ppo_curriculum/ppo01/checkpoints/`).
- **`nocurr01`**: el mismo PPO entrenado directamente en la tarea completa, 1 semilla (`models/ppo_curriculum/nocurr01/`).
- Recompensa en ambos: `AssistRewardWeights` por defecto (los pesos exactos quedan guardados en cada `config.json` de `logs/`).
- Imitación del PPO (BC y DAgger sobre el asistente, `models/il/il01/`): copian al PPO (coinciden en el 99 % de decisiones). No se usan en RLHF.

### 2.2 Elección del checkpoint de partida (semillas 25000–25199, controlador programado)

| Modelo | Recompensa | Peticiones | Caídas avisadas | Ofertas innecesarias |
|---|---|---|---|---|
| ppo01 100k | +6,85 | 92,4 % | 40/44 | 26 |
| ppo01 200k | +9,11 | 95,7 % | 43/44 | 0 |
| **ppo01 301k** | **+9,17** | 94,6 % | 42/43 | 0 |
| ppo01 401k | +8,74 | 93,8 % | 44/45 | 1 |
| ppo01 501k (final) | +8,33 | 90,1 % | 43/44 | 0 |
| nocurr01 501k | +9,08 | 92,0 % | 44/45 | 17 |

Se elige la 301k **por estar en la meseta de rendimiento (200k–400k)**, no por ser un máximo aislado. Frente al modelo final, +0,83 de
recompensa a favor de la 301k, IC 95 % [0,47; 1,20]. Se descarta `nocurr01` por ofertas innecesarias, no por la recompensa (parecida).
**Una sola semilla de entrenamiento por modelo**: la comparación curriculum / sin curriculum es una observación, no una prueba.

### 2.3 Fine-tuning con la navegación neuronal (301k → 352k)

- Parte de la 301k; +51.200 pasos; learning rate 5e-5 (el original era 3e-4); misma recompensa; navegación DAgger r4 congelada (hash idéntico antes y después).
- Evaluación periódica (40 episodios, semillas 30000+): recompensa entre +10,2 y +10,6 sin tendencia.

### 2.4 Original (301k) frente a adaptado (352k) (semillas 26000–26199, 200 episodios, DAgger r4)

| Métrica | Original | Adaptado | Diferencia (IC 95 % bootstrap, mismas semillas) |
|---|---|---|---|
| Recompensa | +9,20 | +9,34 | +0,14 [−0,11; +0,38] |
| Peticiones atendidas | 168/172 | 169/171 | — |
| Caídas avisadas / total | 39/39 | 38/40 (2 abiertas al acabar) | — |
| Ofertas que no llegan | 128 | 104 | −0,12/episodio [−0,21; −0,04] |
| Choques por episodio | 0,030 | 0,015 | −0,015 [−0,035; 0,000] |
| Falsas alarmas / ofertas innecesarias | 0 / 2 | 0 / 0 | — |

## 3. Qué se puede decir y qué no

**Se puede decir**
1. El PPO asistencial funciona con la navegación neuronal de Iria sin pérdida demostrable: recompensa DAgger − programado de −0,13 [−0,41; +0,12] (original) y −0,07 [−0,39; +0,21] (adaptado), los dos intervalos incluyen el 0.
2. El fine-tuning redujo las **ofertas de ayuda que no llegan** (128 → 104), con intervalo que no incluye el 0.

**No se puede decir**
1. Que el modelo adaptado sea «mejor» o «significativamente superior»: la recompensa total (+0,14, IC que incluye el 0), las peticiones, los choques (el IC llega justo a 0) y las caídas no muestran diferencia concluyente.
2. Que la reducción de ofertas fuera de alcance sea una mejora asistencial. En la recompensa esas ofertas **no cuestan nada** (`unwanted_offer` solo penaliza ofertas sin petición); es un cambio de comportamiento medible, no necesariamente una ganancia.
3. Que el curriculum ayude (hay un solo `nocurr01`) ni que el resultado sea general (una semilla de entrenamiento, un fine-tuning, margen pequeño: el PPO ya atendía ~97 % de las peticiones).
4. Nada del **test final** (semillas 40000+): no se ha usado.

**Detalle a señalar en la memoria**: en el adaptado, 2 de 40 caídas seguían sin avisar al terminar el episodio (0 ignoradas, porque la persona
aún estaba en el suelo). Con 40 caídas no es concluyente en ningún sentido, pero es justo el tipo de resultado que la fase 3 vigila.

## 4. Salvedades de método (para el apartado de limitaciones)

- **Navegación entrenada contra otro PPO**: `dagger_s2_r4` se entrenó y validó con `ppo01/latest.zip` (501k), no con la 301k
  (`controller.json`, campo `high_level_sha256`). El paso 2 de la elección (semillas 25000+) mide la 301k con DAgger r4: −0,13 de recompensa
  respecto al controlador programado, sin pérdida demostrable. Se asume que la 301k es compatible; no se ha reentrenado nada para comprobarlo.
- **Observaciones exactas**: el asistente recibe posiciones y actividad exactas (incluido «caído», aunque la persona esté en otra habitación). Es una simplificación del entorno.
- **Métrica de caídas**: la antigua métrica «caídas ignoradas» no contaba las caídas abiertas al terminar; la evaluación común (`rl/assist_evaluation.py`) ya cuenta *caídas avisadas / caídas totales*, incluidas las pendientes.
- **Selección con semillas ya usadas**: 25000–25199 y 26000–26199 han servido para elegir y comparar. No sirven como test. El test es 40000–49999 (`housekeeper/pbrl/seeds.py`).

## 5. Lo que queda pendiente de esta fase

- Test final (40000+): **una sola vez**, al final de la fase 6, con los modelos definitivos.
- Si se quiere reforzar la conclusión «navegación neuronal sin pérdida», repetir con más semillas de entrenamiento: no está previsto.
