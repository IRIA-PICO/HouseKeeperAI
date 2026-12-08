# HouseKeeperAI

Proyecto final de Reinforcement Learning (Universidad de Deusto). **HK-01** es un robot asistencial
simulado en MuJoCo: vive en una casa con una persona, la acompaña, atiende sus peticiones de ayuda y
avisa si se cae.

## Arquitectura

Hay dos niveles de decisión:

```
ALTO NIVEL (qué hacer, 1 decisión por segundo)
    PPO de Lucía | BC | DAgger | regla fija
        -> 7 acciones: acercarse, seguir, esperar, ofrecer ayuda, alejarse, avisar, volver a la base

BehaviorExecutor (programado): A* planifica la ruta y cede el paso a la persona

BAJO NIVEL (cómo moverse, 10 veces por segundo)
    ScriptedController (programado, por defecto)  |  PPO de navegación (--nav-model)
        -> velocidad y giro
```

El asistente se entrena en `AssistEnv` y la navegación por separado en `NavEnv`.

## Estructura

```
HouseKeeperAI/
├── housekeeper/
│   ├── envs/        # casa, persona, AssistEnv, NavEnv, controladores
│   ├── rl/          # entrenamiento, evaluación, curriculum, BC
│   ├── robot/       # robot HK-01
│   ├── assets/      # modelos MuJoCo
│   ├── scripts/     # todo lo que se ejecuta
│   └── tests/
├── models/          # modelos seleccionados (ver models/README.md)
├── logs/            # curvas de los modelos de alto nivel
├── data/demos/      # demostraciones para Behavioral Cloning
├── results/         # evaluaciones guardadas
├── runs/            # entrenamientos de navegación (local, no se sube)
├── experiments/     # experimentos y archivo
└── docs/            # estado del proyecto y plan
```

## Instalación

Probado con Python 3.13.7, stable-baselines3 2.9.2, torch 2.15, gymnasium 1.4.0 y mujoco 4.0.1.

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Todos los comandos se ejecutan desde `HouseKeeperAI` con el entorno activado.

## Comandos principales

### Tests (unos 7 minutos)

```bat
python -m pytest
```

### Ver el asistente

```bat
rem Con ScriptedController
python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 3

rem Con nuestro controlador neuronal
python -m housekeeper.scripts.train_ppo_curriculum --run ppo01 --eval --render --episodes 3 --nav-model models\nav\curr_s3\final_model.zip

rem Imitation learning (DAgger)
python -m housekeeper.scripts.train_il --run il01 --eval --render --episodes 3

rem Regla fija ante una caída
python -m housekeeper.scripts.demo --event fall
```

### Ver la navegación

```bat
python -m housekeeper.scripts.demo_nav --model models\nav\curr_s3\final_model.zip --person
python -m housekeeper.scripts.demo_nav --policy expert --person
python -m housekeeper.scripts.teleop_robot --scene house
```

### Entrenar navegación

```bat
rem Prueba rápida (10.000 pasos, ~1 minuto)
python -m housekeeper.scripts.train_nav

rem Experimento: PPO con curriculum
python -m housekeeper.scripts.train_nav --curriculum --name curr_s4 --timesteps 300000 --person --seed 4

rem Behavioral Cloning y después PPO
python -m housekeeper.scripts.train_bc --demos data\demos\demos_200_20261204-184231
python -m housekeeper.scripts.train_nav --resume models\nav\bc_200\final_model.zip --timesteps 150000 --name bc_ppo_s1

tensorboard --logdir runs
```

Cada entrenamiento crea una carpeta nueva en `runs/`.

### Evaluar y consultar resultados

```bat
python -m housekeeper.scripts.evaluate_nav --model models\nav\curr_s3\final_model.zip --person --seed 25000 --episodes 200
python -m housekeeper.scripts.analyze_results "results/models/conv_s*_person_*" "results/models/curr_s*_person_*"
```

Semillas 25000+ para validación. Las 40000+ se reservan para el test final.

### Entrenar el asistente

```bat
python -m housekeeper.scripts.train_ppo_curriculum --run ppo02
python -m housekeeper.scripts.train_il --run il02
```

## Cómo trabajamos con Git

Las dos trabajamos directamente sobre `main`.

```bat
rem Antes de empezar
git pull --ff-only

rem Al terminar
git status
git add <archivos>
git commit -m "Qué he cambiado"
git pull --no-rebase
git push
```

- Cada una en sus archivos, y avisar antes de crear un script nuevo.
- No usar `git push --force`, `git reset --hard` ni `git clean`.
- `runs/` no se sube. Para compartir un modelo, ver `models/README.md`.

## Integrantes

- Iria Picó: navegación (bajo nivel)
- Lucía Diez: asistente (alto nivel)
