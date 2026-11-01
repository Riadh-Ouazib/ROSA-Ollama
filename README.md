# ROSA–Ollama

Test de [ROSA](https://github.com/nasa-jpl/rosa) avec des modèles Ollama locaux
sur un TurtleBot3 simulé dans Gazebo. Le but est de comparer la fiabilité des
modèles, surtout les petits.

Il faut Linux, Docker et Ollama. ROS 2 Jazzy et Gazebo tournent dans Docker,
Ollama sur la machine hôte.

## Démarrage

Avec Ollama démarré :

```bash
ollama pull qwen3:1.7b
cp .env.example .env
sudo docker build -f docker/Dockerfile -t rosa-ollama .
sudo docker run --rm --init --name rosa-sim --network host \
  --shm-size=512m --env-file .env rosa-ollama \
  ros2 launch /app/simulation.launch.py
```

La simulation tourne sans fenêtre. Dans un autre terminal :

```bash
sudo docker exec rosa-sim /ros_entrypoint.sh \
  python main.py "Utilise get_robot_position pour donner la position du robot. /no_think"
```

Pour tester les outils directement :

```bash
sudo docker exec rosa-sim /ros_entrypoint.sh python robot_tools.py position
sudo docker exec rosa-sim /ros_entrypoint.sh python robot_tools.py avance --duration 2
```

L’avance ne gère pas les obstacles. Le modèle se règle dans `.env`.
Pour arrêter : `sudo docker stop rosa-sim`.

[Papier ROSA](https://arxiv.org/abs/2410.06472)
