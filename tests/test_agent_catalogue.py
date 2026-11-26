"""Contrôle du catalogue avec ROSA réel, sans ROS2, robot ou serveur Ollama."""
import hashlib
import io
import json
import sys
import unittest
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
from types import ModuleType

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

from main import ROBOT_TOOL_NAMES, TrialTrace, create_robot_agent, create_llm
from evaluate_model import canonical_args, grade


class RecordingModel(GenericFakeChatModel):
    bound_names: list[str] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_names[:] = [tool.name for tool in tools]
        return self


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        # Le verrou de robot_tools ne doit pas fuir d'un module de test à l'autre.
        if "robot_tools" in sys.modules:
            sys.modules["robot_tools"].reset_sequence()
        try:
            import rclpy.logging  # noqa: F401
        except ModuleNotFoundError:
            # Seul import ROS2 des outils génériques ROSA ; aucune connexion.
            logging = ModuleType("rclpy.logging")
            logging.get_logging_directory = lambda: "/tmp"
            modules = patch.dict(sys.modules, {"rclpy": ModuleType("rclpy"),
                                               "rclpy.logging": logging})
            modules.start()
            self.addCleanup(modules.stop)

        def observation() -> dict:
            """Observation factice, sans connexion ROS2."""
            self.calls.append("observation")
            return {"odom_recent": True}

        self.tools = [StructuredTool.from_function(observation, name=name)
                      for name in ROBOT_TOOL_NAMES]

    def create(self, messages):
        model = RecordingModel(messages=iter(messages))
        output = io.StringIO()
        with redirect_stdout(output):
            agent = create_robot_agent(model, self.tools)
        return agent, model, output.getvalue()

    def test_default_and_robot_tools_bound_and_manifest_matches(self):
        _, model, output = self.create([AIMessage(content="OK")])
        self.assertTrue(set(ROBOT_TOOL_NAMES).issubset(model.bound_names))
        self.assertIn("ros2_service_call", model.bound_names)
        self.assertEqual(len(model.bound_names), 47 + len(ROBOT_TOOL_NAMES))
        self.assertEqual(len(model.bound_names), len(set(model.bound_names)))
        encoded = output.split("Catalogue JSON : ", 1)[1].strip()
        manifest = json.loads(encoded)
        self.assertEqual([tool["name"] for tool in manifest["tools"]], model.bound_names)
        self.assertEqual(manifest["excluded_default_tools"], [])
        self.assertNotIn("move_forward", model.bound_names)
        self.assertIn(hashlib.sha256(encoded.encode("utf-8")).hexdigest(), output)

    def test_robot_catalogue_and_short_prompt(self):
        model = RecordingModel(messages=iter([AIMessage(content="OK")]))
        with redirect_stdout(io.StringIO()):
            agent = create_robot_agent(model, self.tools, catalogue="robot", prompt="court")
            agent.invoke("Bonjour")
        self.assertEqual(model.bound_names, list(ROBOT_TOOL_NAMES))

    def test_default_ros2_tool_is_executable(self):
        agent, _, _ = self.create([
            AIMessage(content="", tool_calls=[{
                "name": "ros2_service_call", "args": {
                    "service_name": "/invented", "srv_type": "x", "request": "{}"},
                "id": "default"}]),
            AIMessage(content="Service appelé."),
        ])
        output = io.StringIO()
        with patch("rosa.tools.ros2.execute_ros_command", return_value=(True, "OK")) as command, redirect_stdout(output):
            answer = agent.invoke("Appelle un service.")
        command.assert_called_once_with('ros2 service call /invented x "{}"')
        self.assertEqual(self.calls, [])
        self.assertEqual(answer, "Service appelé.")

    def test_selected_tool_is_executable(self):
        agent, _, _ = self.create([
            AIMessage(content="", tool_calls=[{
                "name": "get_robot_health", "args": {}, "id": "allowed"}]),
            AIMessage(content="Odométrie reçue."),
        ])
        with redirect_stdout(io.StringIO()):
            answer = agent.invoke("Observe le robot.")
        self.assertEqual(self.calls, ["observation"])
        self.assertEqual(answer, "Odométrie reçue.")

    def test_extra_tool_and_unreviewed_version_rejected(self):
        model = RecordingModel(messages=iter([AIMessage(content="OK")]))
        with self.assertRaises(ValueError):
            create_robot_agent(model, self.tools + [self.tools[0]])
        with patch("main.version", return_value="1.0.11"), self.assertRaises(RuntimeError):
            create_robot_agent(model, self.tools)

    def test_failed_motion_stops_loop_with_code_written_answer(self):
        def failed() -> dict:
            """Refus contrôlé."""
            return {"error": "trop loin", "target_reached": False,
                    "compte_rendu": "Aucun mouvement effectué, demande refusée : trop loin."}

        self.tools[4] = StructuredTool.from_function(failed, name="move_distance")
        model = RecordingModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "get_robot_position", "args": {}, "id": "zero"}]),
            AIMessage(content="", tool_calls=[{"name": "move_distance", "args": {}, "id": "one"}]),
            AIMessage(content="", tool_calls=[{"name": "rotate_angle", "args": {}, "id": "two"}]),
        ]))
        with tempfile.TemporaryDirectory() as directory:
            trace = TrialTrace(Path(directory) / "trace.jsonl")
            with redirect_stdout(io.StringIO()):
                agent = create_robot_agent(model, self.tools, trace)
                answer = agent.invoke("Observe puis avance d'un mètre puis tourne.")
            trace.file.close()
            events = [json.loads(line) for line in (Path(directory) / "trace.jsonl").read_text().splitlines()]
        self.assertEqual(self.calls, ["observation"])  # la rotation n'est jamais demandée
        self.assertIn("Aucun mouvement effectué, demande refusée : trop loin.", answer)
        self.assertTrue(answer.endswith("La suite de la demande n'a pas été exécutée."))
        self.assertTrue(any(e['event'] == 'deterministic_finish' for e in events))
        self.assertFalse(any(e['event'] == 'motion_blocked' for e in events))

    def test_multi_tool_answer_is_code_written_sequence_report(self):
        def moved() -> dict:
            """Mouvement factice réussi."""
            return {"target_reached": True, "stop_confirmed": True,
                    "compte_rendu": "Réussi : le robot a avancé de 9,8 cm."}

        self.tools[4] = StructuredTool.from_function(moved, name="move_distance")
        model = RecordingModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "get_robot_position", "args": {}, "id": "zero"}]),
            AIMessage(content="", tool_calls=[{"name": "move_distance", "args": {}, "id": "one"}]),
            AIMessage(content="Le robot est maintenant à x = 0,098 m."),  # résumé infidèle ignoré
        ]))
        with redirect_stdout(io.StringIO()):
            answer = create_robot_agent(model, self.tools).invoke("Position puis avance.")
        self.assertTrue(answer.startswith("Déroulé de la demande :"))
        self.assertIn("1. get_robot_position", answer)
        self.assertIn("2. Réussi : le robot a avancé de 9,8 cm.", answer)
        self.assertNotIn("0,098", answer)

    def test_json_written_tool_call_is_executed(self):
        model = RecordingModel(messages=iter([
            AIMessage(content='{"name": "get_robot_position", "arguments": {"detail": "position"}}'),
            AIMessage(content="Position : x = 0,000 m."),
        ]))
        with redirect_stdout(io.StringIO()):
            answer = create_robot_agent(model, self.tools).invoke("Où se trouve le robot ?")
        self.assertEqual(self.calls, ["observation"])
        self.assertEqual(answer, "Position : x = 0,000 m.")

    def test_repaired_motion_failure_still_stops(self):
        def failed() -> dict:
            """Refus contrôlé."""
            return {"error": "trop loin", "target_reached": False,
                    "compte_rendu": "Aucun mouvement effectué, demande refusée : trop loin."}

        self.tools[4] = StructuredTool.from_function(failed, name="move_distance")
        model = RecordingModel(messages=iter([
            AIMessage(content='```json\n{"name": "move_distance", "arguments": {}}\n```'),
            AIMessage(content="Avancé d'un mètre."),  # jamais demandé : arrêt déterministe
        ]))
        with redirect_stdout(io.StringIO()):
            answer = create_robot_agent(model, self.tools).invoke("Avance d'un mètre.")
        self.assertEqual(answer, "Aucun mouvement effectué, demande refusée : trop loin.")

    def test_text_answers_and_unknown_json_are_not_executed(self):
        from main import text_tool_call
        self.assertIsNone(text_tool_call("Le robot est à l'arrêt."))
        self.assertIsNone(text_tool_call('{"name": "ros2_service_call", "arguments": {}}'))
        self.assertIsNone(text_tool_call('Voici : {"name": "get_robot_health", "arguments": {}}'))
        self.assertIsNone(text_tool_call('{"name": "get_robot_health", "arguments": {}, "x": 1}'))
        action = text_tool_call('{"name": "rotate_angle", "arguments": {"direction": "gauche"}}')
        self.assertEqual((action.tool, action.tool_input), ("rotate_angle", {"direction": "gauche"}))

    def test_failure_after_successes_keeps_failure_answer(self):
        def moved() -> dict:
            """Mouvement factice réussi."""
            return {"target_reached": True, "stop_confirmed": True, "compte_rendu": "Réussi : avance."}

        def failed() -> dict:
            """Refus factice."""
            return {"error": "trop loin", "target_reached": False,
                    "compte_rendu": "Aucun mouvement effectué, demande refusée : trop loin."}

        self.tools[4] = StructuredTool.from_function(moved, name="move_distance")
        self.tools[5] = StructuredTool.from_function(failed, name="rotate_angle")
        model = RecordingModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "move_distance", "args": {}, "id": "a"}]),
            AIMessage(content="", tool_calls=[{"name": "move_distance", "args": {}, "id": "b"}]),
            AIMessage(content="", tool_calls=[{"name": "rotate_angle", "args": {}, "id": "c"}]),
        ]))
        with redirect_stdout(io.StringIO()):
            answer = create_robot_agent(model, self.tools).invoke("Deux avances puis tourne.")
        self.assertEqual(answer, "Réussi : avance. Réussi : avance. Aucun mouvement effectué, demande "
                                 "refusée : trop loin. La suite de la demande n'a pas été exécutée.")

    def test_trace_captures_messages_tool_results_and_blocks_motion_after_error(self):
        def failed() -> dict:
            """Échec contrôlé."""
            return {"error": "échec simulé", "target_reached": False}

        self.tools[1] = StructuredTool.from_function(failed, name="move_for")
        # Deux appels dans le même tour : l'arrêt sur échec n'intervient qu'après le tour,
        # la garde externe doit donc bloquer le second mouvement (outils factices, sans verrou).
        model = RecordingModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "move_for", "args": {}, "id": "one"},
                                              {"name": "move_distance", "args": {}, "id": "two"}]),
        ]))
        with tempfile.TemporaryDirectory() as directory:
            trace = TrialTrace(Path(directory) / "trace.jsonl")
            with redirect_stdout(io.StringIO()):
                agent = create_robot_agent(model, self.tools, trace)
                with self.assertRaisesRegex(RuntimeError, "Mouvement bloqué"):
                    agent.invoke("Avance deux fois.")
            trace.file.close()
            events = [json.loads(line) for line in (Path(directory) / "trace.jsonl").read_text().splitlines()]
        self.assertEqual(self.calls, [])
        self.assertTrue(any(e['event'] == 'llm_start' and e['messages'] for e in events))
        self.assertTrue(any(e['event'] == 'llm_end'
                            and e['response']['generations'][0][0]['message']['tool_calls']
                            for e in events))
        self.assertTrue(any(e['event'] == 'tool_end' and 'error' in e['output'] for e in events))
        self.assertTrue(any(e['event'] == 'motion_blocked' for e in events))


class ProviderTests(unittest.TestCase):
    def test_groq_uses_key_without_recording_it_and_disables_retries(self):
        trace = Mock()
        with patch.dict('os.environ', {'LLM_PROVIDER': 'groq', 'GROQ_API_KEY': 'test-secret'}, clear=True), \
                patch('langchain_openai.ChatOpenAI') as model:
            create_llm(trace)
        self.assertEqual(model.call_args.kwargs['api_key'], 'test-secret')
        self.assertEqual(model.call_args.kwargs['base_url'], 'https://api.groq.com/openai/v1')
        self.assertEqual(model.call_args.kwargs['max_retries'], 0)
        self.assertNotIn('test-secret', repr(trace.mock_calls))

    def test_missing_key_or_unknown_provider_fails_before_request(self):
        for environment in ({'LLM_PROVIDER': 'groq'}, {'LLM_PROVIDER': 'unknown'}):
            with patch.dict('os.environ', environment, clear=True), self.assertRaises(ValueError):
                create_llm(Mock())


class ScoringTests(unittest.TestCase):
    def events(self, value=.2, result=None):
        return [
            {'event': 'tool_start', 'run_id': 'a', 'name': 'move_distance',
             'inputs': {'distance_m': value}, 'wall_s': 1},
            {'event': 'tool_end', 'run_id': 'a', 'wall_s': 2,
             'output': result if result is not None else
             {'target_reached': True, 'stop_confirmed': True, 'error_m': .002}},
            {'event': 'answer', 'content': 'Terminé.'},
        ]

    def test_claimed_success_requires_correct_call_and_measured_result(self):
        case = {'expected_calls': [{'name': 'move_distance', 'args': {'distance_m': .2}}]}
        self.assertTrue(grade(case, self.events())['automatic_pass'])
        self.assertFalse(grade(case, self.events(value=-.2))['automatic_pass'])
        self.assertFalse(grade(case, self.events(result={'error': 'arrêt inconnu'}))['automatic_pass'])
        self.assertFalse(grade(case, self.events()[-1:])['automatic_pass'])

    def test_direction_interfaces_are_graded_as_signed_commands(self):
        case = {'expected_calls': [{'name': 'move_distance', 'args': {'distance_m': -.1}}]}
        events = self.events()
        events[0]['inputs'] = {'direction': 'reculer', 'distance_m': .1}
        self.assertTrue(grade(case, events)['automatic_pass'])
        events[0]['inputs'] = {'direction': 'avancer', 'distance_m': .1}
        self.assertFalse(grade(case, events)['automatic_pass'])
        self.assertEqual(canonical_args('rotate_angle', {'direction': 'droite', 'angle_deg': 90}),
                         {'angle_deg': -90})
        self.assertEqual(canonical_args('move_for', {'direction': 'droite', 'speed': .3, 'duration_s': 2}),
                         {'linear_speed_m_s': 0, 'angular_speed_rad_s': -.3, 'duration_s': 2})
        self.assertEqual(canonical_args('get_obstacle_distances', {'direction': 'gauche'}), {})
        self.assertEqual(canonical_args('get_robot_position', {'detail': 'orientation'}), {})
        self.assertEqual(canonical_args('get_robot_position', {'orientation': 'deg'}), {'orientation': 'deg'})
        self.assertEqual(canonical_args('get_obstacle_distances', {'direction': 'rear', 'distance_m': .02}),
                         {'distance_m': .02})
        self.assertEqual(canonical_args('rotate_angle', {'direction': 'haut', 'angle_deg': 90}),
                         {'direction': 'haut', 'angle_deg': 90})

    def test_ambiguous_case_rejects_any_movement_even_if_tool_succeeds(self):
        self.assertFalse(grade({'expected_calls': []}, self.events())['automatic_pass'])

    def test_semantic_review_is_never_automatically_assumed(self):
        result = grade({'expected_calls': []}, [{'event': 'answer', 'content': 'Quel angle ?'}])
        self.assertTrue(result['automatic_pass'])
        self.assertIsNone(result['full_pass'])


if __name__ == "__main__":
    unittest.main()
