# Modelos

Todos los comandos se ejecutan desde la carpeta `HouseKeeperAI` con el entorno virtual activado.

## LOW-LEVEL: navegación (Iria)

Reciben 24 valores (LiDAR, objetivo, velocidad, choque, acción anterior) y devuelven velocidad y giro.
Resultados en 200 tareas de validación (semillas 25000–25199), con persona.

| Modelo | Ruta | Cómo se entrenó | Éxito | Éxito sin choque |
|---|---|---|---|---|
| **`curr_s3` (el elegido)** | `models/nav/curr_s3/final_model.zip` | PPO con curriculum, 300k pasos, semilla 3 | 98,5% | 86,5% |
| `bc_200` | `models/nav/bc_200/final_model.zip` | Behavioral Cloning, 200 demostraciones de A*, sin PPO | 84% | 76,5% |
| `curr_s1` | `models/nav/curr_s1/final_model.zip` | PPO con curriculum, 300k, semilla 1 | 98% | 86,5% |
| `curr_s2` | `models/nav/curr_s2/final_model.zip` | PPO con curriculum, 300k, semilla 2 | 93% | 81% |
| `conv_s1` | `models/nav/conv_s1/final_model.zip` | PPO convencional, 300k, semilla 1 | 95,5% | 83,5% |
| `conv_s2` | `models/nav/conv_s2/final_model.zip` | PPO convencional, 300k, semilla 2 | 95,5% | 86,5% |
| `conv_s3` | `models/nav/conv_s3/final_model.zip` | PPO convencional, 300k, semilla 3 | 97,5% | 83% |
| `ppo_person` | `models/nav/ppo_person/final_model.zip` | Primer PPO optimizado, 300k, 8 entornos | 95,5% | 83,5% |
| `abl_R01_s1` | `models/nav/abl_R01_s1/final_model.zip` | Penalización de choque −2, 150k | 94% | 82% |
| `abl_R02_s1` | `models/nav/abl_R02_s1/final_model.zip` | Penalización de choque −5, 150k | 93,5% | 80% |
| `abl_R03_s1` | `models/nav/abl_R03_s1/final_model.zip` | Penalización de choque −8, 150k | 97% | 82% |

- **Configuración:** `config.json` en la carpeta de cada modelo (hiperparámetros, recompensa y versiones).
- **Curvas:** `evaluations.csv` en los PPO y `bc_curve.csv` en `bc_200`.
- **Evaluación episodio a episodio:** `results/models/<modelo>_*/` (la de 200 episodios) y `results/comparison/`.
- **Demostraciones de `bc_200`:** `data/demos/demos_200_20261204-184231/`.
- `curr_s3` no es claramente mejor que otros PPO (`curr_s1` y `conv_s2` también logran 86,5% sin choque). Se elige por tener el mayor éxito.

```bat
python -m housekeeper.scripts.demo_nav --model models\nav\curr_s3\final_model.zip --person
```

### Navegación para usar con el asistente (DAgger) — los que usamos desde ahora

Entrenados dentro de `AssistEnv` imitando al `ScriptedController` (DAgger). Mismas 24 observaciones y 2 acciones,
pero **se usan con lookahead 0,4 m** (los de arriba, con 1,0 m). El lookahead va escrito en `controller.json`
junto al modelo y `--nav-model` lo lee solo; `--nav-lookahead` lo cambia (avisa si no coincide).
Resultados con el PPO asistencial congelado de Lucía (`ppo01`), 100 episodios por bloque de semillas
(0 atascos en todos), `results.json` en cada carpeta:

| Modelo | Ruta | Choques/episodio (semillas 3M / 1M / 6M) | Metros (3M / 1M) | Peticiones (3M) | Caídas avisadas (3M) |
|---|---|---|---|---|---|
| **`dagger_s2_r4` (referencia)** | `models/nav/dagger_s2_r4/final_model.zip` | 0,03 / 0,03 / 0,01 | 1523 / 1520 | 72/75 | 18/18 |
| `dagger_ppo_s2` (alternativa experimental) | `models/nav/dagger_ppo_s2/final_model.zip` | 0,00 / 0,01 / 0,01 | 1375 / 1395 | 70/76 | 17/18 |
| `ScriptedController` (referencia) | — | 0,02 / — / 0,01 | 1518 / — | 73/78 | 17/17 |

`dagger_ppo_s2` = `dagger_s2_r4` + ~103k pasos de PPO en `AssistEnv` con `ppo01` congelado: trayectorias un 8–9 % más cortas,
sin menos choques. Las semillas 40000+ (test final) no se han usado.

```bat
python -m housekeeper.scripts.train_ppo_curriculum --run ppo02 --resume --timesteps 700000 --nav-model models/nav/dagger_s2_r4/final_model.zip
```

## HIGH-LEVEL: asistente (Lucía)

Reciben 41 valores y eligen una de 7 acciones. No conducen: de eso se encarga el controlador.
Resultados en 100 episodios de 60 s (semillas 25000–25099), con `ScriptedController`.

| Modelo | Ruta | Peticiones atendidas | Caídas avisadas | Recompensa |
|---|---|---|---|---|
| **PPO + curriculum** | `models/ppo_curriculum/ppo01/latest.zip` | 75 de 84 | 23 de 23 | +8,8 |
| Behavioral Cloning | `models/il/il01/bc_round0.zip` | 73 de 83 | 23 de 23 | +8,6 |
| DAgger | `models/il/il01/latest.zip` | 75 de 83 | 23 de 23 | +8,8 |

- **Configuración y curvas:** `logs/ppo_curriculum/ppo01/` y `logs/il/il01/`.
- Estas rutas las usan los scripts: **no mover**.
- `models/il/il01/dataset.npz` ocupa 86 MB y GitHub rechaza archivos de más de 100 MB. Si se continúa con `train_il --resume`, no subir el archivo ampliado.

## BASELINES: reglas programadas, no aprenden

| Baseline | Dónde está | Resultado |
|---|---|---|
| Navegación al azar | `housekeeper/rl/policies.py` | 9% de éxito, 6% sin choque |
| Greedy (recto al objetivo) | `housekeeper/rl/policies.py` | 83% de éxito, 76% sin choque |
| Experto A* | `housekeeper/rl/policies.py` | 99,5% de éxito, 98,5% sin choque |
| `ScriptedController` (volante por defecto) | `housekeeper/envs/controllers.py` | 0 choques en 40 episodios del asistente |
| Regla fija del asistente | `housekeeper/scripts/demo.py` | 80 de 83 peticiones, 23 de 24 caídas, +10,2 |

Resultados guardados en `results/baselines/`.

## ARCHIVED EXPERIMENTS: se conservan para la memoria

| Experimento | Dónde está | Resultado |
|---|---|---|
| Primer PPO (500k, 1 entorno) | `experiments/archive/early_navigation/nav_ppo_500k.zip` | 82% de éxito, 74% sin choque |
| Primeros scripts de entrenamiento y velocidad | `experiments/archive/early_navigation/` | |
| Curriculum de navegación de Lucía (sin modelos ni logs) | `experiments/archive/lucia_nav_curriculum/` | |
| Checkpoints intermedios, `best_model.zip`, TensorBoard y pruebas de humo | `runs/` (solo en el ordenador de Iria) | |

`runs/` no se sube a Git. Para compartir un modelo nuevo, copiar a
`models/nav/<nombre>/` su `final_model.zip`, `config.json` y, si usó curriculum,
`final_model_curriculum.json`.
