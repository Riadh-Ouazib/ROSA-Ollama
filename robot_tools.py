"""Deux outils ROS2 pour le TurtleBot3 simulé : position et avance courte."""
import argparse
import json
import math
import time
from contextlib import contextmanager

import rclpy
from geometry_msgs.msg import TwistStamped
from langchain_core.tools import tool
from nav_msgs.msg import Odometry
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
        self.create_subscription(Odometry, "/odom", self.receive, qos_profile_sensor_data)
        self.publisher = self.create_publisher(TwistStamped, "/cmd_vel", 10)

    def receive(self, message):
        self.odom = message
        self.received_at = time.monotonic()
        self.sequence += 1

    def wait(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError("Délai dépassé en attendant les données ou le destinataire ROS2.")
            rclpy.spin_once(self, executor=self.executor, timeout_sec=0.05)

    def command(self, speed):
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.twist.linear.x = speed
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


@tool
def get_robot_position() -> dict:
    """Lit /odom et retourne position en mètres, orientation en radians et vitesses.

    La position est exprimée dans le repère retourné, pas forcément dans le monde
    Gazebo. Retourne une erreur si aucune odométrie récente n'est reçue.
    """
    try:
        with robot_connection() as robot:
            robot.wait(lambda: robot.odom is not None)
            return robot.state()
    except (TimeoutError, RuntimeError) as error:
        return {"error": str(error)}


@tool
def move_forward(duration_s: float = 2.0) -> dict:
    """Avance le TurtleBot3 simulé à 0,1 m/s puis demande et vérifie son arrêt.

    Appeler directement cet outil Python avec {"duration_s": 2} pour 2 secondes.
    move_forward n'est pas un service ROS2 : ne pas utiliser ros2_service_call.
    duration_s doit être comprise entre 0,1 et 3 secondes réelles. Ce n'est pas
    une distance précise, ni une navigation avec évitement d'obstacles.
    Retourne les positions avant/après et le déplacement mesuré dans /odom.
    Les limites portent sur chaque appel. Ne pas répéter pour dépasser la durée
    demandée. Une erreur ne signifie pas nécessairement absence de déplacement.
    """
    if not math.isfinite(duration_s) or not 0.1 <= duration_s <= 3.0:
        return {"error": "duration_s doit être finie et comprise entre 0,1 et 3 secondes."}
    try:
        with robot_connection() as robot:
            robot.wait(lambda: robot.odom is not None
                       and robot.publisher.get_subscription_count() > 0)
            before = robot.state()
            started = time.monotonic()
            try:
                while time.monotonic() - started < duration_s:
                    robot.state()  # Arrêter si le flux d'odométrie disparaît.
                    robot.command(0.1)
                    rclpy.spin_once(robot, executor=robot.executor, timeout_sec=0.05)
            finally:
                after = robot.stop()
            return {
                "stop_confirmed": True,
                "duration_requested_wall_s": duration_s,
                "before": before,
                "after": after,
                "displacement_m": math.hypot(after["x_m"] - before["x_m"],
                                             after["y_m"] - before["y_m"]),
            }
    except (TimeoutError, RuntimeError) as error:
        return {"error": str(error), "stop_confirmed": False,
                "note": "Vérifier /odom ; le robot a pu bouger. Ne pas réessayer automatiquement."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["position", "avance"])
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()
    result = (get_robot_position.invoke({}) if args.action == "position"
              else move_forward.invoke({"duration_s": args.duration}))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(1 if "error" in result else 0)
