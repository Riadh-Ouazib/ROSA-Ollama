"""Observation et mouvements courts du TurtleBot3 simulé."""
import argparse
import functools
import json
import math
import os
import time
from contextlib import contextmanager
from typing import Annotated, Literal, Optional

import rclpy
from geometry_msgs.msg import TwistStamped
from langchain_core.tools import tool
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions


class Robot(Node):
    def __init__(self, context):
        super().__init__("rosa_robot_tools", context=context)
        self.odom = None
        self.received_at = 0.0
        self.sequence = 0
        self.scan = None
        self.scan_received_at = 0.0
        self.create_subscription(Odometry, "/odom", self.receive, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self.receive_scan, qos_profile_sensor_data)
        self.publisher = self.create_publisher(
            TwistStamped, os.getenv("ROSA_CMD_TOPIC", "/cmd_vel"), 10)

    def receive(self, message):
        self.odom = message
        self.received_at = time.monotonic()
        self.sequence += 1

    def receive_scan(self, message):
        self.scan = message
        self.scan_received_at = time.monotonic()

    def wait(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError("Délai dépassé en attendant les données ou le destinataire ROS2.")
            rclpy.spin_once(self, executor=self.executor, timeout_sec=0.05)

    def command(self, speed, angular_speed=0.0):
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.twist.linear.x = speed
        message.twist.angular.z = angular_speed
        self.publisher.publish(message)

    def state(self):
        if self.odom is None or time.monotonic() - self.received_at > 1.0:
            raise TimeoutError("Pas d'odométrie récente reçue depuis /odom.")
        pose = self.odom.pose.pose
        q = pose.orientation
        return {
            "frame": self.odom.header.frame_id,
            "x_m": pose.position.x,
            "y_m": pose.position.y,
            "yaw_rad": math.atan2(2 * (q.w * q.z + q.x * q.y),
                                  1 - 2 * (q.y * q.y + q.z * q.z)),
            "linear_speed_m_s": self.odom.twist.twist.linear.x,
            "angular_speed_rad_s": self.odom.twist.twist.angular.z,
        }

    def stop(self):
        # Réutiliser le publisher de mouvement pour envoyer l'arrêt.
        sequence = self.sequence
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            self.command(0.0)
            rclpy.spin_once(self, executor=self.executor, timeout_sec=0.05)
        self.wait(lambda: self.sequence > sequence
                  and abs(self.odom.twist.twist.linear.x) < 0.01
                  and abs(self.odom.twist.twist.angular.z) < 0.01, timeout=2.0)
        return self.state()


def summarize_scan(scan) -> dict:
    """Résume quatre secteurs dans le repère du laser, sans conclure à la sécurité."""
    if (not scan.ranges or not math.isfinite(scan.angle_min)
            or not math.isfinite(scan.angle_increment) or scan.angle_increment == 0
            or not math.isfinite(scan.range_min) or not math.isfinite(scan.range_max)
            or not 0 <= scan.range_min < scan.range_max):
        raise ValueError("Métadonnées LaserScan invalides ou mesures absentes.")
    sectors = {name: {"minimum_m": None, "valid_count": 0,
                      "no_return_count": 0, "invalid_count": 0}
               for name in ("front", "left", "rear", "right")}
    names = tuple(sectors)
    for index, distance in enumerate(scan.ranges):
        angle = scan.angle_min + index * scan.angle_increment
        sector = sectors[names[int(((angle + math.pi / 4) % (2 * math.pi))
                                  / (math.pi / 2))]]
        if math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
            sector["valid_count"] += 1
            previous = sector["minimum_m"]
            sector["minimum_m"] = distance if previous is None else min(previous, distance)
        elif distance == math.inf:
            sector["no_return_count"] += 1
        else:
            sector["invalid_count"] += 1
    return {"frame": scan.header.frame_id, "range_min_m": scan.range_min,
            "range_max_m": scan.range_max, "sectors": sectors,
            "note": "Secteurs de 90 degrés dans le repère du laser. minimum_m=null "
                    "signifie aucune distance valide, pas un passage libre. "
                    "Distances depuis le laser, sans correction du gabarit du robot."}


@contextmanager
def robot_connection():
    context = Context()
    # Garder le traitement Python de Ctrl+C pour exécuter le finally d'arrêt.
    rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
    robot = None
    executor = None
    try:
        executor = SingleThreadedExecutor(context=context)
        robot = Robot(context)
        executor.add_node(robot)
        yield robot
    finally:
        if executor is not None:
            executor.shutdown()
        if robot is not None:
            robot.destroy_node()
        context.try_shutdown()


def reports_errors(function):
    """Transforme les erreurs ROS attendues en {"error": ...} pour le LLM."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (TimeoutError, RuntimeError, ValueError) as error:
            return {"error": str(error)}
    return wrapper


@tool
@reports_errors
def get_robot_position(
    detail: Annotated[str, "Information qui intéresse l'utilisateur : \"position\", "
                           "\"orientation\", \"vitesse\" ou \"tout\" (par défaut)."] = "tout",
) -> dict:
    """Donne la position, l'orientation et les vitesses actuelles du robot (odométrie /odom).

    Appeler cet outil pour toute question sur : où est le robot, ses coordonnées
    x et y, son orientation ou son cap (en degrés), sa vitesse, ou s'il est en
    mouvement. Préciser detail si la question porte sur une seule information,
    sinon ne rien passer ; tout est toujours mesuré. Ne pas décrire l'appel :
    l'appeler directement.
    Le champ compte_rendu résume la mesure : le reprendre dans la réponse.
    Repère odométrique, pas forcément le monde Gazebo.
    """
    with robot_connection() as robot:
        robot.wait(lambda: robot.odom is not None)
        return report_pose(robot.state(), detail)


@tool
@reports_errors
def get_obstacle_distances(
    direction: Annotated[str, "Direction qui intéresse l'utilisateur : \"devant\", \"gauche\", "
                              "\"derriere\", \"droite\" ou \"toutes\" (par défaut)."] = "toutes",
) -> dict:
    """Mesure au laser la distance de l'obstacle le plus proche devant, à gauche, derrière et à droite.

    Appeler cet outil pour toute question sur les obstacles, l'espace autour du
    robot ou les distances. Préciser direction si la question porte sur une seule
    direction, sinon ne rien passer. Les quatre directions sont toujours mesurées :
    front = devant, left = gauche, rear = derrière, right = droite (laser aligné
    sur le robot). Ne pas décrire l'appel : l'appeler directement.
    Le champ compte_rendu résume la mesure : le reprendre dans la réponse.
    Une distance inconnue n'est jamais une preuve de passage libre.
    Mesure ponctuelle : elle ne garantit pas qu'un trajet est sûr.
    """
    with robot_connection() as robot:
        robot.wait(lambda: robot.scan is not None)
        age = time.monotonic() - robot.scan_received_at
        if age > 1.0:
            raise TimeoutError("Pas de mesures récentes reçues depuis /scan.")
        return report_scan(summarize_scan(robot.scan), direction)


@tool
@reports_errors
def get_robot_health() -> dict:
    """Vérifie que le robot reçoit ses données et qu'il peut recevoir des commandes de mouvement.

    Appeler cet outil sans aucun argument pour toute question sur l'état des
    capteurs, la réception de l'odométrie (/odom) ou du laser (/scan), ou la
    capacité du robot à recevoir des commandes (/cmd_vel). Ne pas décrire
    l'appel : l'appeler directement. Observe au plus 2 secondes.
    Le champ compte_rendu résume le diagnostic : le reprendre dans la réponse.
    Ne vérifie ni Nav2, ni la batterie, ni la sécurité du trajet.
    """
    with robot_connection() as robot:
        try:
            robot.wait(lambda: robot.odom is not None and robot.scan is not None
                       and robot.publisher.get_subscription_count() > 0, timeout=2.0)
        except TimeoutError:
            pass  # Retourner le diagnostic partiel, y compris en l'absence de robot.
        now = time.monotonic()
        odom_age = None if robot.odom is None else now - robot.received_at
        scan_age = None if robot.scan is None else now - robot.scan_received_at
        return report_health(odom_age, scan_age, robot.publisher.get_subscription_count())


MOVING_LINEAR_M_S, MOVING_ANGULAR_RAD_S = 0.005, 0.01


DETAIL_ALIASES = {
    "orientation": ("orientation", "cap", "angle", "yaw", "heading", "deg", "degres", "degrés"),
    "vitesse": ("vitesse", "vitesses", "speed", "velocity", "mouvement", "moving"),
    "position": ("position", "coordonnees", "coordonnées", "x", "y", "xy", "pose"),
}


def detail_of(detail):
    """Information demandée (orientation, vitesse, position) ou None pour tout."""
    text = str(detail or "").strip().lower()
    return next((key for key, names in DETAIL_ALIASES.items() if text in names), None)


def report_pose(state, detail="tout"):
    """Pose compacte et arrondie : évite les 1e-13 que le petit modèle lit mal."""
    yaw_deg = math.degrees(state["yaw_rad"])
    moving = (abs(state["linear_speed_m_s"]) > MOVING_LINEAR_M_S
              or abs(state["angular_speed_rad_s"]) > MOVING_ANGULAR_RAD_S)
    pose = {"frame": state["frame"], "x_m": round(state["x_m"], 3) + 0.0,
            "y_m": round(state["y_m"], 3) + 0.0, "yaw_deg": round(yaw_deg, 1) + 0.0,
            "linear_speed_m_s": round(state["linear_speed_m_s"], 3) + 0.0,
            "angular_speed_rad_s": round(state["angular_speed_rad_s"], 3) + 0.0,
            "moving": moving}
    motion = (f"robot en mouvement (vitesse {fr(pose['linear_speed_m_s'], 3)} m/s, "
              f"rotation {fr(pose['angular_speed_rad_s'], 3)} rad/s)" if moving
              else "robot à l'arrêt (vitesses nulles)")
    position = (f"position dans le repère {state['frame']} : x = {fr(pose['x_m'], 3)} m, "
                f"y = {fr(pose['y_m'], 3)} m")
    orientation = f"orientation {fr(pose['yaw_deg'])}°"
    parts = {"position": position, "orientation": orientation, "vitesse": motion}
    focus = detail_of(detail)
    order = [focus] + [k for k in parts if k != focus] if focus else list(parts)
    if focus:
        pose["detail"] = focus
    text = " ; ".join(parts[k] for k in order)
    pose["compte_rendu"] = text[0].upper() + text[1:] + ". Mesure odométrique."
    return pose


SECTOR_NAMES = {"front": "devant", "left": "à gauche", "rear": "derrière", "right": "à droite"}


DIRECTION_ALIASES = {
    "front": ("devant", "avant", "front", "forward", "avancer"),
    "left": ("gauche", "left"),
    "rear": ("derriere", "derrière", "arriere", "arrière", "rear", "back", "behind", "reculer"),
    "right": ("droite", "right"),
}


def sector_of(direction):
    """Secteur demandé (front, left, rear, right) ou None pour toutes les directions."""
    text = str(direction or "").strip().lower()
    return next((key for key, names in DIRECTION_ALIASES.items() if text in names), None)


def report_scan(summary, direction="toutes"):
    """Quatre distances arrondies au millimètre ; la direction demandée vient en tête."""
    def phrase(key):
        minimum = summary["sectors"][key]["minimum_m"]
        return (f"{SECTOR_NAMES[key]} {fr(minimum * 100)} cm" if minimum is not None
                else f"{SECTOR_NAMES[key]} distance inconnue")
    result = {}
    for key in SECTOR_NAMES:
        minimum = summary["sectors"][key]["minimum_m"]
        result[f"{key}_m"] = None if minimum is None else round(minimum, 3)
    focus = sector_of(direction)
    caution = " Mesure ponctuelle depuis le laser ; elle ne garantit pas qu'un trajet est sûr."
    if focus is None:
        result["compte_rendu"] = ("Obstacle le plus proche mesuré au laser : "
                                  + ", ".join(phrase(key) for key in SECTOR_NAMES) + "." + caution)
    else:
        result["direction"] = focus
        others = ", ".join(phrase(key) for key in SECTOR_NAMES if key != focus)
        result["compte_rendu"] = (f"Obstacle le plus proche {phrase(focus)}. "
                                  f"Autres directions : {others}." + caution)
    return result


def report_health(odom_age, scan_age, subscribers):
    """Diagnostic compact ; âges arrondis, phrase explicite sur chaque élément."""
    def received(age, name, e=""):
        if age is None:
            return f"{name} jamais reçu{e}"
        if age > 1.0:
            return f"{name} non reçu{e} récemment (dernière donnée il y a {fr(age, 2)} s)"
        return f"{name} reçu{e} (il y a {fr(age, 2)} s)"
    result = {"odom_recent": odom_age is not None and odom_age <= 1.0,
              "scan_recent": scan_age is not None and scan_age <= 1.0,
              "cmd_vel_subscribers": subscribers}
    ready = result["odom_recent"] and subscribers > 0
    listeners = (f"{subscribers} destinataire écoute les commandes de mouvement" if subscribers == 1
                 else f"{subscribers} destinataires écoutent les commandes de mouvement" if subscribers
                 else "aucun destinataire n'écoute les commandes de mouvement")
    result["compte_rendu"] = (f"{received(odom_age, 'Odométrie', 'e')}, {received(scan_age, 'laser')}, "
                              f"{listeners} : le robot {'peut' if ready else 'ne peut pas'} recevoir "
                              "des commandes. Ce diagnostic ne vérifie pas la batterie, ni Nav2, "
                              "ni la sécurité du trajet.")
    return result


# Verrou de séquence : après un mouvement refusé ou échoué, les mouvements suivants de la
# même consigne sont refusés avec un compte rendu lisible (au lieu d'une exception).
SEQUENCE = {"failed": None}


def reset_sequence():
    """À appeler avant chaque nouvelle consigne utilisateur."""
    SEQUENCE["failed"] = None


def sequence_refusal():
    if SEQUENCE["failed"]:
        return refused(f"l'action précédente ({SEQUENCE['failed']}) a échoué ou a été refusée, "
                       "la suite de la séquence est annulée", target_reached=False)
    return None


def remember(name, result):
    """Arme le verrou si ce mouvement a échoué ou a été refusé."""
    if ("error" in result or result.get("stop_confirmed") is False
            or result.get("target_reached") is False):
        SEQUENCE["failed"] = SEQUENCE["failed"] or name
    return result


# Règle « valeur manquante → demander » (étude etude-clarification, variante R7). Si le
# modèle appelle quand même l'outil sans la valeur, l'outil pose la question sans bouger.
VALUE_RULE = (" Uniquement une valeur donnée par l'utilisateur : s'il n'en donne pas, "
              "ne pas appeler l'outil et lui demander la valeur.")
MOVE_FOR_VERBS = {"avancer": "avancer", "reculer": "reculer",
                  "gauche": "pivoter vers la gauche", "droite": "pivoter vers la droite"}

SPEED_DIRECTIONS = {"avancer": (1, 0), "reculer": (-1, 0), "gauche": (0, 1), "droite": (0, -1)}


@tool
def move_for(
    direction: Annotated[Literal["avancer", "reculer", "gauche", "droite"],
                         "Sens demandé : \"avancer\", \"reculer\", ou \"gauche\"/\"droite\" "
                         "pour pivoter sur place."],
    speed: Annotated[Optional[float], "Vitesse, nombre positif : en m/s pour avancer ou reculer "
                     "(au plus 0,1), en rad/s pour gauche ou droite (au plus 0,5)." + VALUE_RULE] = None,
    duration_s: Annotated[Optional[float], "Durée en secondes, de 0,1 à 3." + VALUE_RULE] = None,
) -> dict:
    """Bouge à vitesse constante pendant une durée donnée, puis vérifie l'arrêt.

    Utiliser quand la consigne donne une vitesse et une durée, et non une
    distance ou un angle. Recopier le sens demandé dans direction ; la vitesse
    est toujours positive. Exemple : « pivote vers la droite à 0,2 rad/s pendant
    1 seconde » → direction="droite", speed=0.2, duration_s=1.
    La durée ne garantit ni distance ni angle précis. Aucun évitement d'obstacles.
    Le champ compte_rendu résume le résultat mesuré : le reprendre dans la réponse.
    Ne pas fractionner une demande hors limites.
    En cas d'erreur le robot a pu bouger : ne pas réessayer automatiquement.
    Sans vitesse ou durée données : ne pas appeler l'outil, demander la valeur manquante.
    """
    blocked = sequence_refusal()
    if blocked:
        return blocked
    if speed is None or duration_s is None:
        reason = {(True, True): "la vitesse et la durée ne sont pas précisées",
                  (True, False): "la vitesse n'est pas précisée",
                  (False, True): "la durée n'est pas précisée"}[(speed is None, duration_s is None)]
        return remember("move_for", missing(
            reason, f"À quelle vitesse et pendant combien de secondes dois-je "
                    f"{MOVE_FOR_VERBS[direction]} ?"))
    # La direction fait foi : un signe éventuel sur speed est ignoré.
    linear, angular = SPEED_DIRECTIONS[direction]
    limit = 0.1 if linear else 0.5
    unit = "m/s" if linear else "rad/s"
    problems = [problem for problem in (
        out_of_range("la vitesse", speed, 0.0, limit, lambda v: f"{fr(v, 2)} {unit}", strict_low=True),
        out_of_range("la durée", duration_s, 0.1, 3.0, lambda v: f"{fr(v)} s")) if problem]
    if problems:
        return remember("move_for", refused(" ; ".join(problems)))
    result = drive_for(linear * abs(speed), angular * abs(speed), duration_s)
    return remember("move_for", report_speed(result, direction, abs(speed), duration_s))


def drive_for(linear_speed_m_s, angular_speed_rad_s, duration_s):
    """Commande à vitesse constante, arrêt demandé et vérifié ; bornes revérifiées."""
    if not (in_range(linear_speed_m_s, -0.1, 0.1) and in_range(angular_speed_rad_s, -0.5, 0.5)
            and in_range(duration_s, 0.1, 3.0)):
        return {"error": "Paramètres hors limites : vitesse linéaire ±0,1 m/s, "
                         "angulaire ±0,5 rad/s, durée de 0,1 à 3 s ; valeurs finies requises."}
    try:
        with robot_connection() as robot:
            robot.wait(lambda: robot.odom is not None
                       and robot.publisher.get_subscription_count() > 0)
            before = robot.state()
            started = time.monotonic()
            try:
                while time.monotonic() - started < duration_s:
                    robot.state()
                    robot.command(linear_speed_m_s, angular_speed_rad_s)
                    rclpy.spin_once(robot, executor=robot.executor, timeout_sec=0.05)
            finally:
                after = robot.stop()
            return {"stop_confirmed": True, "before": before, "after": after,
                    "duration_requested_wall_s": duration_s,
                    "linear_speed_requested_m_s": linear_speed_m_s,
                    "angular_speed_requested_rad_s": angular_speed_rad_s,
                    "displacement_m": math.hypot(after["x_m"] - before["x_m"],
                                                 after["y_m"] - before["y_m"]),
                    "yaw_change_rad": angle_diff(after["yaw_rad"], before["yaw_rad"])}
    except (TimeoutError, RuntimeError) as error:
        return {"error": str(error), "stop_confirmed": False,
                "note": "Vérifier /odom ; le robot a pu bouger. Ne pas réessayer automatiquement."}


TRANSLATION_SIGNS = {"avancer": 1, "reculer": -1}


@tool
def move_distance(
    direction: Annotated[Literal["avancer", "reculer"],
                         "Sens demandé par l'utilisateur : \"avancer\" ou \"reculer\"."],
    distance_m: Annotated[Optional[float],
                          "Distance en mètres, nombre positif de 0,02 à 0,50." + VALUE_RULE] = None,
) -> dict:
    """Avance ou recule en ligne droite d'une distance en mètres, puis vérifie l'arrêt.

    Recopier le sens demandé dans direction et la distance, toujours positive et
    convertie en mètres, dans distance_m. Exemples : « avance de 20 cm » →
    direction="avancer", distance_m=0.2 ; « recule de 10 cm » →
    direction="reculer", distance_m=0.1. Distance de 0,02 à 0,50 m.
    Tolérance finale 0,01 m, mesure via /odom.
    Le champ compte_rendu résume le résultat mesuré : le reprendre dans la réponse.
    Aucun évitement d'obstacles. Ne pas fractionner une demande hors limites.
    En cas d'erreur, le robot a pu bouger ; ne pas réessayer automatiquement.
    Sans distance donnée (« avance ») : ne pas appeler l'outil, demander « Sur quelle distance ? ».
    """
    blocked = sequence_refusal()
    if blocked:
        return blocked
    if distance_m is None:
        return remember("move_distance", missing(
            "la distance n'est pas précisée", f"Sur quelle distance dois-je {direction} ?"))
    # La direction fait foi : un signe éventuel sur distance_m est ignoré.
    problem = out_of_range("la distance", distance_m, 0.02, 0.5, lambda v: f"{fr(v * 100)} cm")
    if problem:
        return remember("move_distance", refused(problem, target_reached=False))
    distance = TRANSLATION_SIGNS[direction] * abs(distance_m)
    return remember("move_distance", report_target(move_to_target(distance, rotation=False),
                                                   direction, rotation=False))


ROTATION_SIGNS = {"gauche": 1, "droite": -1}


@tool
def rotate_angle(
    direction: Annotated[Literal["gauche", "droite"],
                         "Sens demandé par l'utilisateur : \"gauche\" ou \"droite\"."],
    angle_deg: Annotated[Optional[float],
                         "Angle en degrés, nombre positif de 5 à 180." + VALUE_RULE] = None,
) -> dict:
    """Tourne sur place vers la gauche ou la droite d'un angle en degrés, puis vérifie l'arrêt.

    Recopier le sens demandé dans direction et l'angle, toujours positif, dans
    angle_deg. Exemples : « tourne à droite de 90 degrés » → direction="droite",
    angle_deg=90 ; « demi-tour par la gauche » → direction="gauche", angle_deg=180.
    Rotation relative à l'orientation actuelle, de 5 à 180 degrés. Demander une
    précision si l'angle manque. Tolérance finale 2 degrés, mesure via /odom.
    Le champ compte_rendu résume le résultat mesuré : le reprendre dans la réponse.
    Aucun évitement d'obstacles. Ne pas fractionner une demande hors limites.
    En cas d'erreur, le robot a pu bouger ; ne pas réessayer automatiquement.
    Sans angle donné (« tourne à droite ») : ne pas appeler l'outil, demander « De combien de degrés ? ».
    """
    blocked = sequence_refusal()
    if blocked:
        return blocked
    if angle_deg is None:
        return remember("rotate_angle", missing(
            "l'angle n'est pas précisé", f"De combien de degrés dois-je tourner vers la {direction} ?"))
    # La direction fait foi : un signe éventuel sur angle_deg est ignoré.
    problem = out_of_range("l'angle", angle_deg, 5, 180, lambda v: f"{fr(v)}°", e="")
    if problem:
        return remember("rotate_angle", refused(problem, target_reached=False))
    angle = ROTATION_SIGNS[direction] * abs(angle_deg)
    return remember("rotate_angle", report_target(move_to_target(math.radians(angle), rotation=True),
                                                  direction, rotation=True))


def fr(value, digits=1):
    """Nombre au format français, pour les comptes rendus."""
    return f"{value:.{digits}f}".replace(".", ",")


def out_of_range(name, value, low, high, show, strict_low=False, e="e"):
    """Explique en clair quelle borne est franchie ; None si la valeur est admise.

    La comparaison est faite ici plutôt que par le modèle, qui se trompe sur les
    comparaisons numériques (« 80 cm est inférieure à 50 cm »).
    """
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return f"{name} demandé{e} n'est pas un nombre fini"
    size = abs(value)
    if size > high:
        return f"{name} demandé{e} ({show(size)}) dépasse le maximum autorisé de {show(high)} par mouvement"
    if size < low or (strict_low and size == low):
        bound = f"doit être supérieur{e} à" if strict_low else f"est inférieur{e} au minimum autorisé de"
        return f"{name} demandé{e} ({show(size)}) {bound} {show(low)}"
    return None


def refused(message, **fields):
    """Refus avant tout mouvement, rédigé comme un constat destiné à l'utilisateur.

    Pas de consigne impérative ici : le petit modèle la recopie dans sa réponse.
    """
    return {"error": message, **fields,
            "compte_rendu": f"Aucun mouvement effectué, demande refusée : {message}."}


def missing(reason, question):
    """Valeur absente : aucun mouvement, la question est rédigée par le code."""
    return {"error": reason, "clarification": question, "target_reached": False,
            "compte_rendu": f"Aucun mouvement effectué : {reason}. {question}"}


def stop_sentence(result):
    return "Arrêt confirmé." if result.get("stop_confirmed") else "Arrêt NON confirmé."


def report_target(result, direction, rotation):
    """Résultat compact pour le LLM ; le compte rendu est calculé à partir des mesures.

    Les états odométriques complets (radians, vitesses résiduelles) sont retirés :
    ils n'aident pas à rendre compte et favorisent les interprétations inventées.
    """
    unit = "deg" if rotation else "m"
    compact = {"direction": direction}
    compact.update({k: result[k] for k in ("target_reached", "stop_confirmed", "error",
                                           "stop_error", "note") if k in result})
    for name in ("requested", "measured", "error", "tolerance"):
        key = f"{name}_{unit}"
        if key in result:
            compact[key] = round(result[key], 2 if rotation else 4)
    measured = result.get(f"measured_{unit}")
    requested = result.get(f"requested_{unit}")
    if measured is None:
        compact["compte_rendu"] = (f"Échec : {result.get('error', 'résultat inconnu')}. "
                                   f"Mouvement non mesuré ; le robot a pu bouger. {stop_sentence(result)}")
        return compact
    if rotation:
        done = (f"a tourné vers la {'gauche' if measured > 0 else 'droite'} de {fr(abs(measured))}°"
                if abs(measured) >= 0.5 else "n'a pratiquement pas tourné")
        asked = f"{fr(abs(requested), 0)}° vers la {direction}"
        gap = f"écart {fr(abs(result['error_deg']))}°, tolérance 2°"
    else:
        done = (f"a {'avancé' if measured > 0 else 'reculé'} de {fr(abs(measured) * 100)} cm"
                if abs(measured) >= 0.002 else "n'a pratiquement pas bougé")
        asked = f"{direction} de {fr(abs(requested) * 100)} cm"
        gap = f"écart {fr(abs(result['error_m']) * 100)} cm, tolérance 1 cm"
    status = "Réussi" if result.get("target_reached") else f"Échec ({result.get('error', 'cible non atteinte')})"
    compact["compte_rendu"] = (f"{status} : le robot {done} (demandé : {asked} ; {gap}). "
                               f"{stop_sentence(result)}")
    return compact


def report_speed(result, direction, speed, duration_s):
    """Résultat compact de move_for, avec un compte rendu calculé à partir des mesures."""
    compact = {"direction": direction, "speed": speed, "duration_s": duration_s}
    compact.update({k: result[k] for k in ("stop_confirmed", "error", "note") if k in result})
    if "displacement_m" not in result:
        compact["compte_rendu"] = (f"Échec : {result.get('error', 'résultat inconnu')}. "
                                   f"Mouvement non mesuré ; le robot a pu bouger. {stop_sentence(result)}")
        return compact
    rotation_deg = math.degrees(result["yaw_change_rad"])
    compact["displacement_m"] = round(result["displacement_m"], 4)
    compact["rotation_deg"] = round(rotation_deg, 1)
    action = {"avancer": "avancé", "reculer": "reculé",
              "gauche": "pivoté vers la gauche", "droite": "pivoté vers la droite"}[direction]
    unit = "m/s" if direction in ("avancer", "reculer") else "rad/s"
    turned = (f"rotation {fr(abs(rotation_deg))}° vers la {'gauche' if rotation_deg > 0 else 'droite'}"
              if abs(rotation_deg) >= 0.5 else "rotation négligeable")
    compact["compte_rendu"] = (f"Le robot a {action} à {fr(speed, 2)} {unit} pendant {fr(duration_s)} s ; "
                               f"mesuré : déplacement {fr(result['displacement_m'] * 100)} cm, {turned}. "
                               f"{stop_sentence(result)}")
    return compact


def in_range(value, lower, upper):
    return math.isfinite(value) and lower <= value <= upper


def angle_diff(a, b):
    """Différence a - b ramenée dans [-pi, pi]."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


def checked(state):
    """Refuse une odométrie contenant des valeurs non finies."""
    if not all(math.isfinite(state[key]) for key in
               ("x_m", "y_m", "yaw_rad", "linear_speed_m_s", "angular_speed_rad_s")):
        raise RuntimeError("Odométrie non finie : mouvement interrompu.")
    return state


class Progress:
    """Avancement mesuré depuis l'état initial : mètres le long du cap, ou radians cumulés."""

    def __init__(self, before, rotation):
        self.before, self.rotation = before, rotation
        self.last_yaw, self.turned = before["yaw_rad"], 0.0

    def measure(self, state):
        before = self.before
        if state["frame"] != before["frame"]:
            raise RuntimeError("Le repère odométrique a changé pendant le mouvement.")
        self.turned += angle_diff(state["yaw_rad"], self.last_yaw)
        self.last_yaw = state["yaw_rad"]
        dx, dy = state["x_m"] - before["x_m"], state["y_m"] - before["y_m"]
        if self.rotation:
            if math.hypot(dx, dy) > 0.02:
                raise RuntimeError("Translation excessive pendant la rotation (> 0,02 m).")
            return self.turned
        yaw = before["yaw_rad"]
        lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if abs(lateral) > 0.02 or abs(self.turned) > 0.10:
            raise RuntimeError("Dérive excessive pendant le déplacement rectiligne.")
        return dx * math.cos(yaw) + dy * math.sin(yaw)


def drive(robot, progress, target, started):
    """Contrôle proportionnel borné jusqu'à la cible ; lève une erreur sinon."""
    rotation = progress.rotation
    tolerance = math.radians(2) if rotation else 0.01
    maximum_speed, minimum_speed = (0.5, 0.08) if rotation else (0.1, 0.02)
    direction = math.copysign(1, target)
    last_progress_at, best_progress = started, 0.0
    while True:
        measured = progress.measure(checked(robot.state()))
        remaining = direction * (target - measured)
        # Viser plus près que la tolérance finale pour garder une marge d'arrêt.
        if remaining <= tolerance / 4:
            return  # Ne pas inverser le mouvement en cas de dépassement.
        now = time.monotonic()
        if now - started >= 15.0:
            raise TimeoutError("Cible non atteinte après 15 secondes réelles.")
        if direction * measured >= best_progress + tolerance / 5:
            best_progress, last_progress_at = direction * measured, now
        if now - last_progress_at >= 2.0:
            raise TimeoutError("Pas de progression mesurée pendant 2 secondes.")
        speed = direction * min(maximum_speed, max(minimum_speed, remaining))
        robot.command(0.0 if rotation else speed, speed if rotation else 0.0)
        rclpy.spin_once(robot, executor=robot.executor, timeout_sec=0.05)


def move_to_target(target, rotation):
    """Déplacement relatif (m ou rad) ; résultat vérifié après l'arrêt effectif."""
    tolerance = math.radians(2) if rotation else 0.01
    result = {"target_reached": False, "stop_confirmed": False}
    try:
        with robot_connection() as robot:
            robot.wait(lambda: robot.odom is not None
                       and robot.publisher.get_subscription_count() > 0)
            before = result["before"] = checked(robot.state())
            progress = Progress(before, rotation)
            started = time.monotonic()
            try:
                drive(robot, progress, target, started)
            except (TimeoutError, RuntimeError) as error:
                result["error"] = str(error)
            finally:
                try:
                    result["after"] = robot.stop()
                    result["stop_confirmed"] = True
                except (TimeoutError, RuntimeError) as error:
                    result["stop_error"] = str(error)
                    result.setdefault("error", "Arrêt non confirmé.")
            result["elapsed_wall_s"] = time.monotonic() - started
            if result["stop_confirmed"]:
                measured = progress.measure(checked(result["after"]))
                scale = 180 / math.pi if rotation else 1
                unit = "deg" if rotation else "m"
                result.update({f"requested_{unit}": target * scale,
                               f"measured_{unit}": measured * scale,
                               f"error_{unit}": (target - measured) * scale,
                               f"tolerance_{unit}": tolerance * scale})
                result["target_reached"] = "error" not in result and abs(target - measured) <= tolerance
                if not result["target_reached"]:
                    result.setdefault("error", "Position finale hors tolérance après l'arrêt.")
    except (TimeoutError, RuntimeError) as error:
        result["error"] = str(error)
    if "error" in result:
        result["note"] = "Le robot a pu bouger. Ne pas réessayer automatiquement."
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["position", "obstacles", "etat", "mouvement",
                                           "distance", "rotation"])
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--linear", type=float, default=0.0)
    parser.add_argument("--angular", type=float, default=0.0)
    parser.add_argument("--distance", type=float, help="Distance signée en mètres")
    parser.add_argument("--angle", type=float, help="Angle signé en degrés")
    args = parser.parse_args()
    if args.action == "distance" and args.distance is None:
        parser.error("distance nécessite --distance en mètres")
    if args.action == "rotation" and args.angle is None:
        parser.error("rotation nécessite --angle en degrés")
    actions = {"position": (get_robot_position, {}), "obstacles": (get_obstacle_distances, {}),
               "etat": (get_robot_health, {}),
               "distance": (move_distance, {"direction": "avancer" if args.distance >= 0 else "reculer",
                                            "distance_m": abs(args.distance)}
                            if args.distance is not None else {}),
               "rotation": (rotate_angle, {"direction": "gauche" if args.angle >= 0 else "droite",
                                           "angle_deg": abs(args.angle)}
                            if args.angle is not None else {}),
               "mouvement": (None, {})}
    action, arguments = actions[args.action]
    # Commande manuelle : vitesses signées et arcs restent possibles hors LLM.
    result = (drive_for(args.linear, args.angular, args.duration) if action is None
              else action.invoke(arguments))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(1 if "error" in result else 0)
