# ROSA–Ollama

Pilotage en français d'un TurtleBot3 Burger simulé (Gazebo, sans fenêtre) : le LLM (Ollama sur l'hôte) choisit des outils Python via ROSA ; ROS 2 Jazzy et Gazebo tournent dans Docker.

## Structure
- `main.py` — point d'entrée (température fixée à 0, verbosité ROSA activée dans le code, pas via `.env`).
- `robot_tools.py` — outils exposés au LLM.
- `docker/` — environnement ROS 2 / Gazebo.
- `docs/` — bilans, protocole pilote, plan de travail ; `results/` — sorties d'expériences.
- `README.md`, `TESTS_RAPIDES.md` — guide de test manuel.

## Configuration
- `.env` (copie de `.env.example`) : `LLM_PROVIDER=ollama`, `OLLAMA_MODEL` (ex. `qwen3:4b`), `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX`, `OLLAMA_NUM_PREDICT`. **Ne jamais écraser ni afficher `.env`** (contient des clés API).
- Dépendance principale : `jpl-rosa[ollama]==1.0.10`.
- Matériel : RTX 3050 4 Gio ; préférer qwen3:1.7b / 4b.

## Prérequis d'exécution
`docker ps` et `ollama list` doivent répondre. En cas de `permission denied` sur Docker, c'est à l'utilisateur d'exécuter la commande `sudo` dans son terminal.

## Règles
- Le robot concerné est uniquement le robot simulé.
- Ne pas modifier les résultats existants dans `results/` ; écrire les nouveaux essais dans un sous-dossier distinct.
- Documentation en français.
