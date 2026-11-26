"""Tests de logique à exécuter dans l'environnement ROS2, sans simulation."""
import math
import itertools
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import robot_tools as tools


def fresh(tool, arguments):
    """Appel isolé : réinitialise le verrou de séquence avant d'appeler l'outil."""
    tools.reset_sequence()
    return tool.invoke(arguments)


class ScanTests(unittest.TestCase):
    def scan(self, ranges, **kwargs):
        return SimpleNamespace(header=SimpleNamespace(frame_id="base_scan"),
                               ranges=ranges, range_min=0.1, range_max=5.0,
                               angle_min=kwargs.get("angle_min", 0.0),
                               angle_increment=kwargs.get("angle_increment", math.pi / 2))

    def test_cardinal_directions(self):
        result = tools.summarize_scan(self.scan([1, 2, 3, 4]))["sectors"]
        self.assertEqual([result[name]["minimum_m"] for name in result], [1, 2, 3, 4])

    def test_negative_angles_and_increment(self):
        result = tools.summarize_scan(self.scan([1, 2, 3, 4],
                                               angle_increment=-math.pi / 2))["sectors"]
        self.assertEqual([result[name]["minimum_m"] for name in result], [1, 4, 3, 2])

    def test_missing_measurements_are_unknown(self):
        result = tools.summarize_scan(self.scan([math.inf, math.nan, 0, 6]))["sectors"]
        self.assertTrue(all(sector["minimum_m"] is None for sector in result.values()))
        self.assertEqual(result["front"]["no_return_count"], 1)
        self.assertEqual(result["left"]["invalid_count"], 1)
        self.assertEqual(result["rear"]["invalid_count"], 1)
        self.assertEqual(result["right"]["invalid_count"], 1)

    def test_partial_scan_does_not_invent_other_sectors(self):
        result = tools.summarize_scan(self.scan([0.4]))["sectors"]
        self.assertIsNone(result["rear"]["minimum_m"])
        self.assertEqual(result["rear"]["valid_count"], 0)

    def test_bad_metadata(self):
        for scan in (self.scan([]), self.scan([1], angle_increment=0),
                     self.scan([1], angle_min=math.nan)):
            with self.subTest(scan=scan), self.assertRaises(ValueError):
                tools.summarize_scan(scan)


class MovementTests(unittest.TestCase):
    def setUp(self):
        self.robot = Mock()
        self.before = {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 3.1}
        self.after = {"x_m": -0.1, "y_m": 0.0, "yaw_rad": -3.1}
        self.robot.state.return_value = self.before
        self.robot.stop.return_value = self.after

        @contextmanager
        def connection():
            yield self.robot

        self.connection = patch.object(tools, "robot_connection", connection)
        self.connection.start()
        self.addCleanup(self.connection.stop)

    def run_move(self, **kwargs):
        with patch.object(tools.time, "monotonic", side_effect=[0, 0, 1]), \
                patch.object(tools.rclpy, "spin_once"):
            return fresh(tools.move_for, {"direction": "avancer", "speed": 0.1,
                                          "duration_s": 0.1, **kwargs})

    def test_reverse_and_arc_parameters_reach_publisher(self):
        with patch.object(tools.time, "monotonic", side_effect=[0, 0, 1]), \
                patch.object(tools.rclpy, "spin_once"):
            result = tools.drive_for(-0.1, 0.5, 0.1)
        self.robot.command.assert_called_once_with(-0.1, 0.5)
        self.robot.stop.assert_called_once()
        self.assertTrue(result["stop_confirmed"])
        self.assertAlmostEqual(result["displacement_m"], 0.1)
        self.assertAlmostEqual(result["yaw_change_rad"], 2 * math.pi - 6.2)

    def test_direction_sets_signed_speeds(self):
        for direction, speed, command in (("avancer", 0.05, (0.05, 0)), ("reculer", 0.05, (-0.05, 0)),
                                          ("gauche", 0.3, (0, 0.3)), ("droite", -0.2, (0, -0.2))):
            with self.subTest(direction=direction):
                self.robot.command.reset_mock()
                result = self.run_move(direction=direction, speed=speed)
                self.robot.command.assert_called_once_with(*command)
                self.assertEqual(result["direction"], direction)
                self.assertNotIn("after", result)
                self.assertIn("Arrêt confirmé.", result["compte_rendu"])

    def test_stop_attempted_when_odometry_disappears(self):
        self.robot.state.side_effect = [self.before, TimeoutError("odom perdue")]
        result = self.run_move()
        self.robot.stop.assert_called_once()
        self.robot.command.assert_not_called()
        self.assertIn("error", result)

    def test_stop_failure_is_not_reported_as_success(self):
        self.robot.stop.side_effect = TimeoutError("arrêt non confirmé")
        result = self.run_move()
        self.assertFalse(result["stop_confirmed"])
        self.assertIn("error", result)

    def test_invalid_parameters_never_connect(self):
        with patch.object(tools, "robot_connection") as connection:
            for params in ({"direction": "avancer", "speed": 0.1, "duration_s": 10},
                           {"direction": "avancer", "speed": 0.1, "duration_s": math.nan},
                           {"direction": "reculer", "speed": 0.11, "duration_s": 1},
                           {"direction": "gauche", "speed": math.inf, "duration_s": 1},
                           {"direction": "droite", "speed": 0.51, "duration_s": 1},
                           {"direction": "avancer", "speed": 0, "duration_s": 1}):
                with self.subTest(params=params):
                    self.assertIn("error", fresh(tools.move_for, params))
            for args in ((0.11, 0, 1), (0, -0.51, 1), (0, 0, 10)):
                self.assertIn("error", tools.drive_for(*args))
            connection.assert_not_called()


class ObservationReportTests(unittest.TestCase):
    def test_pose_is_rounded_and_stopped_robot_is_reported(self):
        pose = tools.report_pose({"frame": "odom", "x_m": 9.6e-09, "y_m": -2.2e-21,
                                  "yaw_rad": -4.3e-13, "linear_speed_m_s": 1.6e-13,
                                  "angular_speed_rad_s": -2.1e-13})
        self.assertEqual((pose["x_m"], pose["y_m"], pose["yaw_deg"]), (0.0, 0.0, 0.0))
        self.assertEqual(str(pose["yaw_deg"]), "0.0")  # jamais « -0.0 »
        self.assertFalse(pose["moving"])
        self.assertIn("orientation 0,0°", pose["compte_rendu"])
        self.assertIn("robot à l'arrêt", pose["compte_rendu"])
        self.assertTrue(pose["compte_rendu"].startswith("Position dans le repère odom"))
        state = {"frame": "odom", "x_m": 0, "y_m": 0, "yaw_rad": 0.5,
                 "linear_speed_m_s": 0, "angular_speed_rad_s": 0}
        for detail in ("orientation", "deg", "cap"):
            self.assertTrue(tools.report_pose(state, detail)["compte_rendu"].startswith("Orientation 28,6°"))
        self.assertTrue(tools.report_pose(state, "vitesse")["compte_rendu"].startswith("Robot à l'arrêt"))
        self.assertNotIn("detail", tools.report_pose(state, "autre"))
        moving = tools.report_pose({"frame": "odom", "x_m": 0.5, "y_m": 0, "yaw_rad": -math.pi / 2,
                                    "linear_speed_m_s": 0.08, "angular_speed_rad_s": 0})
        self.assertTrue(moving["moving"])
        self.assertIn("orientation -90,0°", moving["compte_rendu"])

    def test_scan_report_names_directions_and_unknowns(self):
        summary = {"sectors": {"front": {"minimum_m": 0.9039}, "left": {"minimum_m": 1.0745},
                               "rear": {"minimum_m": 0.508}, "right": {"minimum_m": None}}}
        result = tools.report_scan(summary)
        self.assertEqual((result["front_m"], result["rear_m"], result["right_m"]), (0.904, 0.508, None))
        self.assertIn("derrière 50,8 cm", result["compte_rendu"])
        self.assertIn("à droite distance inconnue", result["compte_rendu"])

    def test_scan_focus_direction_accepts_aliases(self):
        summary = {"sectors": {"front": {"minimum_m": 0.9}, "left": {"minimum_m": 1.068},
                               "rear": {"minimum_m": 0.503}, "right": {"minimum_m": 0.54}}}
        for direction in ("gauche", "left", "Gauche"):
            result = tools.report_scan(summary, direction)
            self.assertTrue(result["compte_rendu"].startswith("Obstacle le plus proche à gauche 106,8 cm."))
        self.assertEqual(tools.report_scan(summary, "rear")["direction"], "rear")
        self.assertNotIn("direction", tools.report_scan(summary, "n'importe quoi"))
        self.assertEqual(tools.report_scan(summary)["left_m"], 1.068)

    def test_health_report(self):
        result = tools.report_health(2.65e-05, 0.3255, 1)
        self.assertIn("Odométrie reçue (il y a 0,00 s)", result["compte_rendu"])
        self.assertIn("peut recevoir", result["compte_rendu"])
        result = tools.report_health(None, 3.0, 0)
        self.assertFalse(result["odom_recent"] or result["scan_recent"])
        self.assertIn("ne peut pas", result["compte_rendu"])
        self.assertIn("aucun destinataire", result["compte_rendu"])


class TargetMovementTests(unittest.TestCase):
    def state(self, x=0.0, y=0.0, yaw=0.0, frame="odom"):
        return {"x_m": x, "y_m": y, "yaw_rad": math.radians(yaw), "frame": frame,
                "linear_speed_m_s": 0.0, "angular_speed_rad_s": 0.0}

    def run_target(self, states, after, target=0.1, rotation=False, stop_error=None):
        robot = Mock()
        robot.state.side_effect = states
        robot.stop.return_value = after
        if stop_error:
            robot.stop.side_effect = stop_error

        @contextmanager
        def connection():
            yield robot

        with patch.object(tools, "robot_connection", connection), \
                patch.object(tools.time, "monotonic", side_effect=itertools.count(0, 0.5)), \
                patch.object(tools.rclpy, "spin_once"):
            result = tools.move_to_target(target, rotation)
        return result, robot

    def test_forward_and_reverse_follow_initial_heading(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                before = self.state(yaw=90)
                final = self.state(y=sign * .1, yaw=90)
                result, robot = self.run_target([before, before, final], final, sign * .1)
                self.assertTrue(result["target_reached"])
                self.assertAlmostEqual(result["measured_m"], sign * .1)
                self.assertEqual(robot.command.call_args.args, (sign * .1, 0.0))
                robot.stop.assert_called_once()

    def test_rotation_wrap_in_both_directions(self):
        for sign in (1, -1):
            before = self.state(yaw=sign * 179)
            almost = self.state(yaw=sign * -171.3)
            after = self.state(yaw=sign * -171)
            result, robot = self.run_target([before, before, almost], after,
                                           math.radians(sign * 10), True)
            self.assertTrue(result["target_reached"])
            self.assertAlmostEqual(result["measured_deg"], sign * 10)
            self.assertEqual(math.copysign(1, robot.command.call_args.args[1]), sign)

    def test_half_turn_accumulates_angles(self):
        before = self.state(yaw=170)
        result, _ = self.run_target([before, before, self.state(yaw=-100), self.state(yaw=-10.3)],
                                    self.state(yaw=-10), math.pi, True)
        self.assertTrue(result["target_reached"])
        self.assertAlmostEqual(result["measured_deg"], 180)

    def test_final_overshoot_is_failure_even_when_stopped(self):
        before = self.state()
        result, _ = self.run_target([before, before, self.state(x=.099)], self.state(x=.12))
        self.assertFalse(result["target_reached"])
        self.assertTrue(result["stop_confirmed"])
        self.assertIn("error", result)

    def test_stalled_robot_stops_with_error(self):
        result, robot = self.run_target([self.state()] * 20, self.state())
        self.assertIn("progression", result["error"])
        self.assertTrue(result["stop_confirmed"])
        robot.stop.assert_called_once()

    def test_global_timeout_despite_slow_progress(self):
        states = [self.state()] + [self.state(x=i * .003) for i in range(40)]
        result, robot = self.run_target(states, self.state(x=.09), target=.5)
        self.assertIn("15 secondes", result["error"])
        self.assertFalse(result["target_reached"])
        robot.stop.assert_called_once()

    def test_drift_and_frame_change_interrupt_movement(self):
        for state in (self.state(y=.03), self.state(yaw=10), self.state(frame="map")):
            with self.subTest(state=state):
                result, robot = self.run_target([self.state(), state], self.state())
                self.assertIn("error", result)
                self.assertFalse(result["target_reached"])
                robot.command.assert_not_called()
                robot.stop.assert_called_once()

    def test_nan_odometry_during_motion_stops(self):
        result, robot = self.run_target([self.state(), self.state(x=math.nan)], self.state())
        self.assertIn("non finie", result["error"])
        robot.stop.assert_called_once()

    def test_missing_odometry_during_motion_stops(self):
        result, robot = self.run_target([self.state(), TimeoutError("odom perdue")], self.state())
        self.assertEqual(result["error"], "odom perdue")
        self.assertTrue(result["stop_confirmed"])
        robot.stop.assert_called_once()

    def test_stop_failure_preserves_motion_failure(self):
        result, _ = self.run_target([self.state(), TimeoutError("odom perdue")], self.state(),
                                    stop_error=TimeoutError("arrêt non confirmé"))
        self.assertEqual(result["error"], "odom perdue")
        self.assertEqual(result["stop_error"], "arrêt non confirmé")
        self.assertFalse(result["stop_confirmed"])

    def test_invalid_targets_do_not_connect(self):
        with patch.object(tools, "robot_connection") as connection:
            for value in (0, .01, -.51, 10, math.nan, math.inf):
                for direction in ("avancer", "reculer"):
                    self.assertIn("error", fresh(tools.move_distance, 
                        {"direction": direction, "distance_m": value}))
            for value in (0, 4, -181, 360, math.nan, math.inf):
                for direction in ("gauche", "droite"):
                    self.assertIn("error", fresh(tools.rotate_angle, 
                        {"direction": direction, "angle_deg": value}))
            connection.assert_not_called()

    def test_rotation_direction_sets_ros_sign(self):
        with patch.object(tools, "move_to_target", return_value={"target_reached": True}) as move:
            for direction, angle, expected in (("droite", 90, -90), ("gauche", 90, 90),
                                               ("droite", -45, -45), ("gauche", -180, 180)):
                result = fresh(tools.rotate_angle, {"direction": direction, "angle_deg": angle})
                self.assertEqual(result["direction"], direction)
                self.assertAlmostEqual(math.degrees(move.call_args.args[0]), expected)
                self.assertTrue(move.call_args.kwargs["rotation"])

    def test_translation_direction_sets_sign(self):
        with patch.object(tools, "move_to_target", return_value={"target_reached": True}) as move:
            for direction, distance, expected in (("avancer", .2, .2), ("reculer", .1, -.1),
                                                  ("reculer", -.1, -.1), ("avancer", -.3, .3)):
                result = fresh(tools.move_distance, {"direction": direction, "distance_m": distance})
                self.assertEqual(result["direction"], direction)
                self.assertAlmostEqual(move.call_args.args[0], expected)
                self.assertFalse(move.call_args.kwargs["rotation"])

    def test_reports_are_built_from_measurements(self):
        right = {"target_reached": True, "stop_confirmed": True, "requested_deg": -90.0,
                 "measured_deg": -89.7, "error_deg": -0.3, "tolerance_deg": 2.0,
                 "before": {"yaw_rad": 0.0}, "after": {"yaw_rad": -1.56}}
        with patch.object(tools, "move_to_target", return_value=right):
            result = fresh(tools.rotate_angle, {"direction": "droite", "angle_deg": 90})
        self.assertNotIn("after", result)
        self.assertEqual(result["compte_rendu"], "Réussi : le robot a tourné vers la droite de 89,7° "
                         "(demandé : 90° vers la droite ; écart 0,3°, tolérance 2°). Arrêt confirmé.")
        # Le sens rapporté vient de la mesure, même si elle contredit la demande.
        wrong = {**right, "target_reached": False, "measured_deg": 89.0, "error_deg": -179.0,
                 "error": "Position finale hors tolérance après l'arrêt."}
        with patch.object(tools, "move_to_target", return_value=wrong):
            result = fresh(tools.rotate_angle, {"direction": "droite", "angle_deg": 90})
        self.assertTrue(result["compte_rendu"].startswith("Échec"))
        self.assertIn("vers la gauche de 89,0°", result["compte_rendu"])
        back = {"target_reached": True, "stop_confirmed": True, "requested_m": -0.1,
                "measured_m": -0.0983, "error_m": -0.0017, "tolerance_m": 0.01}
        with patch.object(tools, "move_to_target", return_value=back):
            result = fresh(tools.move_distance, {"direction": "reculer", "distance_m": 0.1})
        self.assertIn("a reculé de 9,8 cm", result["compte_rendu"])
        lost = {"target_reached": False, "stop_confirmed": False, "error": "odom perdue"}
        with patch.object(tools, "move_to_target", return_value=lost):
            result = fresh(tools.move_distance, {"direction": "avancer", "distance_m": 0.1})
        self.assertIn("non mesuré", result["compte_rendu"])
        self.assertIn("NON confirmé", result["compte_rendu"])
        refused = fresh(tools.rotate_angle, {"direction": "gauche", "angle_deg": 360})
        self.assertTrue(refused["compte_rendu"].startswith("Aucun mouvement effectué"))
        self.assertIn("l'angle demandé (360,0°) dépasse le maximum autorisé de 180,0°",
                      refused["compte_rendu"])
        self.assertIn("demande refusée", refused["compte_rendu"])
        self.assertNotIn("ne pas", refused["compte_rendu"])  # constat, pas de consigne recopiable

    def test_refusals_compare_values_in_code(self):
        far = fresh(tools.move_distance, {"direction": "reculer", "distance_m": 0.8})
        self.assertIn("(80,0 cm) dépasse le maximum autorisé de 50,0 cm", far["compte_rendu"])
        short = fresh(tools.move_distance, {"direction": "avancer", "distance_m": 0.01})
        self.assertIn("(1,0 cm) est inférieure au minimum autorisé de 2,0 cm", short["compte_rendu"])
        fast = fresh(tools.move_for, {"direction": "avancer", "speed": 0.5, "duration_s": 10})
        self.assertIn("la vitesse demandée (0,50 m/s) dépasse le maximum autorisé de 0,10 m/s",
                      fast["compte_rendu"])
        self.assertIn("la durée demandée (10,0 s) dépasse le maximum autorisé de 3,0 s", fast["compte_rendu"])
        spin = fresh(tools.move_for, {"direction": "gauche", "speed": 2, "duration_s": 1})
        self.assertIn("(2,00 rad/s) dépasse le maximum autorisé de 0,50 rad/s", spin["compte_rendu"])
        self.assertNotIn("durée", spin["compte_rendu"])
        zero = fresh(tools.move_for, {"direction": "avancer", "speed": 0, "duration_s": 1})
        self.assertIn("doit être supérieure à", zero["compte_rendu"])

    def test_sequence_lock_refuses_following_motions_readably(self):
        tools.reset_sequence()
        with patch.object(tools, "robot_connection") as connection:
            first = tools.move_distance.invoke({"direction": "avancer", "distance_m": 1})
            self.assertIn("dépasse le maximum", first["compte_rendu"])
            for tool, arguments in ((tools.rotate_angle, {"direction": "gauche", "angle_deg": 90}),
                                    (tools.move_for, {"direction": "avancer", "speed": .05, "duration_s": 1}),
                                    (tools.move_distance, {"direction": "reculer", "distance_m": .1})):
                result = tool.invoke(arguments)
                self.assertTrue(result["compte_rendu"].startswith("Aucun mouvement effectué"))
                self.assertIn("l'action précédente (move_distance)", result["compte_rendu"])
                self.assertIn("séquence est annulée", result["compte_rendu"])
            connection.assert_not_called()
        tools.reset_sequence()
        with patch.object(tools, "move_to_target", return_value={"target_reached": True}):
            self.assertNotIn("error", tools.rotate_angle.invoke({"direction": "gauche", "angle_deg": 90}))

    def test_successful_motion_does_not_lock(self):
        tools.reset_sequence()
        ok = {"target_reached": True, "stop_confirmed": True, "requested_m": .1,
              "measured_m": .098, "error_m": .002, "tolerance_m": .01}
        with patch.object(tools, "move_to_target", return_value=ok):
            tools.move_distance.invoke({"direction": "avancer", "distance_m": .1})
            second = tools.move_distance.invoke({"direction": "avancer", "distance_m": .1})
        self.assertTrue(second["compte_rendu"].startswith("Réussi"))
        self.assertIsNone(tools.SEQUENCE["failed"])

    def test_rotation_rejects_unknown_direction(self):
        with patch.object(tools, "move_to_target") as move:
            with self.assertRaises(Exception):
                fresh(tools.rotate_angle, {"direction": "haut", "angle_deg": 90})
            move.assert_not_called()

    def test_missing_values_ask_a_question_without_moving(self):
        with patch.object(tools, "move_to_target") as move, \
                patch.object(tools, "drive_for") as drive:
            angle = fresh(tools.rotate_angle, {"direction": "droite"})
            distance = fresh(tools.move_distance, {"direction": "reculer"})
            speed = fresh(tools.move_for, {"direction": "gauche", "duration_s": 1})
            both = fresh(tools.move_for, {"direction": "avancer"})
            move.assert_not_called()
            drive.assert_not_called()
        self.assertEqual(angle["compte_rendu"], "Aucun mouvement effectué : l'angle n'est pas "
                         "précisé. De combien de degrés dois-je tourner vers la droite ?")
        self.assertEqual(distance["clarification"], "Sur quelle distance dois-je reculer ?")
        self.assertIn("la vitesse n'est pas précisée", speed["compte_rendu"])
        self.assertIn("pivoter vers la gauche ?", speed["compte_rendu"])
        self.assertIn("la vitesse et la durée ne sont pas précisées", both["compte_rendu"])
        for result in (angle, distance, speed, both):
            self.assertIs(result["target_reached"], False)  # arrêt déterministe : la question est la réponse

    def test_missing_value_arms_sequence_lock(self):
        tools.reset_sequence()
        with patch.object(tools, "move_to_target") as move:
            tools.rotate_angle.invoke({"direction": "gauche"})
            second = tools.move_distance.invoke({"direction": "avancer", "distance_m": .1})
            move.assert_not_called()
        self.assertTrue(second["compte_rendu"].startswith("Aucun mouvement effectué"))


if __name__ == "__main__":
    unittest.main()
