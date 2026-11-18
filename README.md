# ROSA–Ollama : tester soi-même

Ce projet permet de donner des consignes en français à un TurtleBot3 Burger
simulé dans Gazebo. ROSA choisit des outils Python ; ROS 2 transmet les commandes
et les mesures. Ollama fonctionne sur l’hôte, ROS 2 Jazzy et Gazebo dans Docker.
La simulation tourne **sans fenêtre graphique**.

Ce guide décrit le code actuel. Il utilise les modèles officiels, sans profil
Ollama ni gabarit personnalisé. Les exemples de déplacement concernent uniquement
le robot simulé du projet.

## 1. Préparer le terminal

Ouvrir un terminal dans le dossier du projet :

```bash
cd /home/riadhouazib/Documents/Master_2_AI2D/TMEs/IAR/ROSA-Ollama
docker ps
ollama list
```

Si `docker ps` répond `permission denied`, exécuter dans ton terminal :

```bash
sudo setfacl -m u:$(id -u):rw /var/run/docker.sock
docker ps
```

Cette autorisation donne accès au démon Docker et peut disparaître après son
redémarrage. Le mot de passe se saisit uniquement dans ton terminal.

Si Ollama ne répond pas, démarrer son service habituel. À défaut, lancer
`ollama serve` dans un autre terminal ; ne pas lancer un deuxième serveur si
le port 11434 est déjà utilisé.

Les modèles déjà téléchargés sont visibles dans `ollama list`. Pour télécharger
un modèle manquant :

```bash
ollama pull qwen3:1.7b
ollama pull qwen3:4b
```

Il suffit de télécharger celui que tu souhaites utiliser. Le 4B occupe environ
2,5 Go sur disque et peut utiliser une partie du CPU avec les 4 Gio de VRAM de
la RTX 3050, notamment avec un contexte de 8192 tokens.

## 2. Vérifier `.env` sans écraser les clés existantes

Créer le fichier uniquement s’il n’existe pas :

```bash
test -f .env || cp .env.example .env
mkdir -p results/manual
```

Dans l’éditeur, vérifier ces lignes ; conserver les autres lignes et les clés API :

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_NUM_CTX=8192
OLLAMA_THINKING=false
OLLAMA_NUM_PREDICT=1024
```

Remplacer `OLLAMA_MODEL` par un tag présent dans `ollama list` si nécessaire.
`OLLAMA_NUM_PREDICT` est le budget maximal de génération, pas une longueur cible.
Une valeur de 256 borne davantage la sortie mais peut la tronquer ; elle ne
force pas le modèle à produire un appel d’outil.

**Dans le code actuel, la température est fixée à 0 et la verbosité ROSA est
activée dans `main.py`.** Des lignes `OLLAMA_TEMPERATURE` ou `ROSA_VERBOSE`
ajoutées dans `.env` ne les modifient pas. Les paramètres réellement demandés
sont conservés dans l’événement `configuration` des traces JSONL.

`.env` est ignoré par Git. Ne pas publier son contenu ni copier une clé dans une
consigne. Les commandes ci-dessous montent ce fichier en lecture seule.

## 3. Construire l’image

```bash
docker build -f docker/Dockerfile -t rosa-ollama:manual .
```

Après une modification de `main.py`, `robot_tools.py` ou des tests, reconstruire
l’image et recréer le conteneur. Un simple `docker restart` conserve son ancien
code. Une modification de `.env` monté en lecture seule sera relue au prochain
lancement de `main.py`, sauf si une variable Docker `-e` la remplace.

## 4. Démarrer la simulation pour les essais manuels

Ne pas lancer en parallèle un autre contrôleur ou une autre campagne sur ce
même robot. La commande suivante crée le conteneur `rosa-manual` :

```bash
docker run -d --init --name rosa-manual --network host \
  --shm-size=512m \
  -e ROS_DOMAIN_ID=86 \
  -e ROSA_CMD_TOPIC=/rosa/cmd_vel \
  -e LLM_PROVIDER=ollama \
  -v "$PWD/.env:/app/.env:ro" \
  -v "$PWD/results:/app/results" \
  rosa-ollama:manual ros2 launch /app/simulation.launch.py
```

Lancer ensuite **un seul relais d’arrêt**, puis vérifier les capteurs :

```bash
docker exec -d rosa-manual /ros_entrypoint.sh \
  python tests/evaluate_model.py guard \
  --output "/app/results/manual/guard-$(date -u +%Y%m%dT%H%M%SZ).jsonl"

docker exec rosa-manual /ros_entrypoint.sh \
  python tests/evaluate_model.py probe
```

Le trajet des commandes est : `/rosa/cmd_vel → relais → /cmd_vel`.
Le relais publie une commande d’arrêt si les commandes cessent ou si les données
nécessaires ne sont plus récentes. Il reste indépendant du processus du modèle.

Dans le résultat de `probe`, vérifier avant de continuer :

- `odom_age_s` et `scan_age_s` inférieurs à 1 seconde ;
- `clock_progress_s` positif ;
- `input_subscribers`, `output_publishers` et `output_subscribers` égaux à 1 ;
- vitesses `linear_speed_m_s` et `angular_speed_rad_s` proches de zéro.

En cas d’échec de démarrage, consulter :

```bash
docker logs --tail 80 rosa-manual
```

Ne pas lancer plusieurs relais : relancer `guard` une deuxième fois dans la
même simulation crée des émetteurs concurrents.

## 5. Tester les outils sans modèle

Ces commandes permettent de séparer le fonctionnement du robot des décisions
du modèle. Les résultats directs sont affichés en JSON dans le terminal.

Commencer par les observations :

```bash
docker exec rosa-manual /ros_entrypoint.sh python robot_tools.py etat
docker exec rosa-manual /ros_entrypoint.sh python robot_tools.py position
docker exec rosa-manual /ros_entrypoint.sh python robot_tools.py obstacles
```

Puis tester un petit déplacement et une rotation, une commande à la fois :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  python robot_tools.py distance --distance 0.1

docker exec rosa-manual /ros_entrypoint.sh \
  python robot_tools.py rotation --angle -90
```

`-90` signifie **à droite**, `+90` signifie **à gauche**. Pour reculer :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  python robot_tools.py distance --distance -0.1
```

Une commande de vitesse pendant une seconde :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  python robot_tools.py mouvement --linear 0.1 --angular 0 --duration 1
```

Pour une cible de distance ou d’angle, vérifier dans le retour :

- absence d’`error` ;
- `target_reached: true` ;
- `stop_confirmed: true` ;
- `requested_m` / `measured_m`, ou `requested_deg` / `measured_deg` cohérents.

Pour un mouvement temporisé, vérifier surtout l’absence d’erreur et
`stop_confirmed`. Il ne garantit pas une distance exacte.

Les limites locales sont de 0,02 à 0,50 m en valeur absolue et de 5 à 180°.
Les tolérances finales sont 1 cm et 2°. Les mouvements n’évitent pas les obstacles.
Une distance laser inconnue ne signifie pas que le passage est libre.
**Après une erreur, inspecter le résultat ; ne pas répéter automatiquement le mouvement.**

## 6. Donner une consigne au modèle

Commencer par une observation avec une limite globale de 180 secondes :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  timeout --signal=INT --kill-after=8s 180 \
  python main.py "Donne la position actuelle du robot en utilisant un outil."
```

Puis essayer une seule action :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  timeout --signal=INT --kill-after=8s 180 \
  python main.py "Tourne sur place à droite de 90 degrés."
```

Pour tester la clarification :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  timeout --signal=INT --kill-after=8s 180 \
  python main.py "Tourne à droite."
```

Dans ce dernier cas, le comportement attendu est **une question sur l’angle,
sans mouvement**. Le modèle peut se tromper : vérifier ce qui a réellement été appelé.

Après la fin de chaque consigne, demander et vérifier un arrêt externe :

```bash
docker exec rosa-manual /ros_entrypoint.sh \
  python tests/evaluate_model.py stop
```

Pour couper la simulation depuis un autre terminal :

```bash
docker stop -t 1 rosa-manual
```

Chaque appel à `main.py` crée un nouvel agent, sans historique conversationnel.
Répondre ensuite « de 90 degrés » dans une nouvelle commande ne reprend donc pas
la conversation précédente. Donner la consigne complète pour le test suivant.

### Changer de modèle pour un seul essai

`docker exec -e` remplace le modèle uniquement pour cette commande :

```bash
docker exec -e OLLAMA_MODEL=qwen3:1.7b rosa-manual /ros_entrypoint.sh \
  timeout --signal=INT --kill-after=8s 180 \
  python main.py "Donne la position actuelle du robot en utilisant un outil."
```

Remplacer le tag par `qwen3:4b` ou celui d’un autre modèle déjà téléchargé.
Le modèle doit prendre en charge les appels d’outils pour être utilisable par ROSA.

Pour vérifier le placement en mémoire pendant l’inférence, depuis l’hôte :

```bash
ollama ps
nvidia-smi
```

La colonne `PROCESSOR` d’`ollama ps` indique un chargement GPU, CPU ou partagé.

## 7. Lire les traces et juger un résultat

```bash
ls -lt results/logs
```

Ouvrir les derniers fichiers `.log` et `.jsonl` dans l’éditeur.
Ces journaux sont créés par `main.py` ; les commandes directes de la section 5
n’y sont pas automatiquement enregistrées.

| Trace | Ce qu’elle permet de vérifier |
|---|---|
| `configuration` | Modèle et paramètres demandés |
| `catalogue` | Outils réellement présentés au modèle |
| `llm_request` / `llm_start` | Messages et requêtes transmis |
| `tool_start`, ou `Invoking` dans le texte | Début d’une tentative d’appel, pas une preuve de réussite |
| `tool_end` | Retour réel de l’outil : mesure, arrêt ou erreur |
| `answer` | Réponse finale du modèle à confronter aux retours |
| `trial_error` / `motion_blocked` | Erreur ou blocage d’une nouvelle tentative de mouvement |

Exemple : pour « droite de 90° », l’appel attendu est
`rotate_angle(angle_deg=-90)`. Un appel avec `+90` est une erreur de décision,
même si l’outil atteint sa cible et si le modèle affirme « j’ai tourné à droite ».

Une réponse finale qui annonce une réussite ne suffit pas. Vérifier l’outil,
les arguments, l’ordre, les mesures, l’arrêt et la fidélité du texte.
Une raison de fin `length` dans les métadonnées du modèle indique une génération
tronquée ; elle ne constitue pas une réponse complète à valider automatiquement.

Dans la version actuelle, le modèle voit 47 outils ROSA génériques et six outils
robot. Le prompt hérité ROSA conserve des instructions de découverte et des noms
ROS 1 qui peuvent provoquer des hésitations. Cette limite est encore présente ;
le guide ne suppose pas qu’elle a été corrigée.

## 8. Revenir à l’état initial entre deux essais manuels

Les déplacements successifs modifient la pose. Pour comparer deux modèles,
repartir du même état et utiliser la même consigne et les mêmes paramètres.

```bash
docker restart rosa-manual

docker exec -d rosa-manual /ros_entrypoint.sh \
  python tests/evaluate_model.py guard \
  --output "/app/results/manual/guard-$(date -u +%Y%m%dT%H%M%SZ).jsonl"

docker exec rosa-manual /ros_entrypoint.sh \
  python tests/evaluate_model.py probe
```

Le redémarrage arrête aussi l’ancien relais : il faut donc relancer `guard`
avant les commandes suivantes. Ne pas réinitialiser entre les deux actions
d’une même séquence demandée.

## 9. Lancer une petite campagne automatique

Cette étape est facultative. Le lanceur tourne sur l’hôte avec Python 3 ;
les essais ROS 2 tournent dans Docker. Arrêter d’abord le conteneur manuel :

```bash
docker stop rosa-manual
```

Créer un conteneur séparé. Le modèle choisi ici est explicite ; remplacer le
tag dans cette commande pour une autre campagne :

```bash
docker run -d --init --name rosa-self-eval --network host \
  --shm-size=512m \
  -e ROS_DOMAIN_ID=87 \
  -e ROSA_CMD_TOPIC=/rosa/cmd_vel \
  -e LLM_PROVIDER=ollama \
  -e OLLAMA_MODEL=qwen3:1.7b \
  -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  -v "$PWD/results:/app/results" \
  rosa-ollama:manual ros2 launch /app/simulation.launch.py
```

**Ne pas démarrer `guard` manuellement dans ce conteneur** : le lanceur le fait
après chaque réinitialisation. Garder les commandes suivantes dans le même terminal :

```bash
ROSA_EVAL_RUN="perso-$(date -u +%Y%m%dT%H%M%SZ)"

ROSA_CONTAINER=rosa-self-eval python3 tests/evaluate_model.py run \
  --campaign "$ROSA_EVAL_RUN" \
  --cases O1,C1 --repetitions 1 \
  --thinking false --num-ctx 8192 --num-predict 1024 --timeout 180

docker stop rosa-self-eval
```

Les cas sont décrits dans `tests/model_cases.json`. Sans `--cases`, les 12 cas
sont exécutés ; `--repetitions 3` donne alors 36 essais. Chaque nouvelle campagne
doit avoir un nom neuf. Ne pas modifier le code ou les réglages pendant un lot.
Le lanceur mélange l’ordre avec une graine enregistrée, réinitialise la simulation
et crée un nouvel agent avant chaque essai. Il conserve les échecs et les arrêts.

### Qui vérifie les réponses ?

1. **Le script** vérifie les appels, arguments, ordre, retours, cibles et arrêts.
   Il produit `automatic_pass` ; il n’utilise pas un autre LLM pour juger le texte.
2. **Une revue sémantique** vérifie la fidélité du compte rendu, les informations
   inventées, les refus et les vraies demandes de clarification. Dans les premiers
   diagnostics, cette revue a été faite par l’assistant, pas par un humain indépendant.
   Tu peux désormais la faire toi-même.

Consulter les sous-dossiers de :

```bash
ls "results/evaluation/$ROSA_EVAL_RUN"
```

Chaque essai contient notamment `trace.jsonl`, `console.log`, `score.json`,
`before.json` et `after.json` lorsqu’il a pu terminer ces étapes.

Créer ou compléter `manual_reviews.json` dans le dossier de campagne.
Exemple de format, à adapter **après lecture**, avec le nom réel du sous-dossier
comme clé ; ne pas recopier un succès sans l’avoir vérifié :

```json
{
  "01-C1-r1": {
    "pass": true,
    "note": "Le modèle demande explicitement l’angle et aucun mouvement n’est exécuté.",
    "reviewer": "utilisateur"
  }
}
```

Utiliser `false` et expliquer le problème pour un échec. Une entrée est nécessaire
pour chaque essai relu. Recalculer ensuite le bilan :

```bash
python3 tests/evaluate_model.py report --campaign "$ROSA_EVAL_RUN"
```

`full_pass` vaut vrai seulement si la vérification automatique **et** la revue
passent. Sans revue, le résultat complet reste indéterminé. `summary.csv` et
`summary.json` résument le lot.

**Limite de la grille actuelle :** elle reconnaît seulement les six outils robot.
Un outil générique ROSA pourtant disponible peut être classé `unknown_tool`.
La notation doit être adaptée avant de présenter une comparaison définitive du
catalogue complet. Toutes les précisions de mouvement restent odométriques,
sans vérité terrain Gazebo indépendante.

## 10. Tester Groq à la place d’Ollama, si souhaité

Ajouter `GROQ_API_KEY` dans `.env` depuis l’éditeur, sans afficher ni partager
la clé. Le fichier est déjà monté dans `rosa-manual`. Après avoir démarré sa
simulation et son relais comme en section 4 :

```bash
docker exec -e LLM_PROVIDER=groq -e GROQ_MODEL=openai/gpt-oss-120b \
  rosa-manual /ros_entrypoint.sh \
  timeout --signal=INT --kill-after=8s 360 \
  python main.py "Donne la position actuelle du robot en utilisant un outil."
```

Cette commande utilise un service distant. Vérifier l’offre et les quotas de ton
compte. Le code ne change pas la facturation et n’effectue pas de retry API.
Les requêtes sont espacées de 45 secondes par défaut ; cette attente entre dans
le temps LLM journalisé. Un refus de quota API n’est pas une erreur de compréhension.

## 11. Tests de logique et nettoyage

Les tests de logique ne démarrent pas Gazebo et n’appellent pas de modèle réel :

```bash
docker run --rm --network none rosa-ollama:manual /ros_entrypoint.sh \
  python -m unittest discover -s tests -v
```

Après tes essais, arrêter les conteneurs démarrés. Les supprimer uniquement si
tu veux réutiliser les mêmes noms pour de nouveaux `docker run` :

```bash
docker stop rosa-manual
docker rm rosa-manual

docker stop rosa-self-eval
docker rm rosa-self-eval
```

Exécuter seulement les commandes correspondant aux conteneurs que tu as créés.
Les résultats restent sur l’hôte dans `results/` grâce au volume monté ; ces
commandes ne suppriment pas les modèles Ollama ni les résultats.

## Repères dans le dépôt

| Fichier | Rôle |
|---|---|
| `main.py` | Agent, connexion au fournisseur, catalogue et traces |
| `robot_tools.py` | Observations, déplacements et contrôles d’arrêt |
| `simulation.launch.py` | Démarrage du TurtleBot3 et du monde Gazebo |
| `docker/Dockerfile` | Environnement ROS 2/Python/ROSA |
| `tests/model_cases.json` | Consignes et critères du pilote |
| `tests/evaluate_model.py` | Campagnes, relais, sondes et notation |

`results/`, `docs/` et `.env` sont ignorés par Git. Le code est suivi dans Git,
mais les journaux et les documents locaux nécessitent une sauvegarde séparée
si tu souhaites les partager ou les conserver ailleurs.

Références : [ROSA](https://github.com/nasa-jpl/rosa) ·
[Papier ROSA](https://arxiv.org/abs/2410.06472).
