"""Essais directs dans une simulation dédiée, démarrée en espace libre.

Exécution explicite uniquement : python tests/simulation_targets.py.
Ces essais déplacent le robot ; ils ne sont pas découverts par unittest.
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robot_tools import get_robot_position, get_obstacle_distances, move_distance, rotate_angle


def main():
    directory = Path(__file__).resolve().parents[1] / "results" / "target-movements"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + ".json")
    records = []

    def record(name, result):
        records.append({"test": name, "result": result})
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
        print(name, json.dumps(result, ensure_ascii=False), flush=True)

    scan = get_obstacle_distances.invoke({})
    record("initial_scan", scan)
    assert "error" not in scan, scan
    # Condition de cette scène de test, pas un mécanisme d'évitement en mouvement.
    distances = [scan[f"{key}_m"] for key in ("front", "left", "rear", "right")]
    assert all(value is not None and value > .35 for value in distances), \
        "Scène initiale trop proche des obstacles"
    assert scan["front_m"] > .7
    for value in (.2, -.2, .5, -.5, .02, -.02):
        result = move_distance.invoke({"direction": "avancer" if value > 0 else "reculer",
                                       "distance_m": abs(value)})
        record(f"distance_{value}", result)
        assert "error" not in result and result["target_reached"] and result["stop_confirmed"], result
        assert abs(result["measured_m"] - value) <= .01
        state = get_robot_position.invoke({})
        assert not state["moving"], state
    for value in (90, -90, 180, -180, 5, -5):
        result = rotate_angle.invoke({"direction": "gauche" if value > 0 else "droite",
                                      "angle_deg": abs(value)})
        record(f"rotation_{value}", result)
        assert "error" not in result and result["target_reached"] and result["stop_confirmed"], result
        assert abs(result["measured_deg"] - value) <= 2
        state = get_robot_position.invoke({})
        assert not state["moving"], state
    before = get_robot_position.invoke({})
    for tool, argument in ((move_distance, {"direction": "avancer", "distance_m": 1}), (rotate_angle, {"direction": "gauche", "angle_deg": 360})):
        result = tool.invoke(argument)
        record(f"invalid_{tool.name}", result)
        assert "error" in result
    after = get_robot_position.invoke({})
    record("after_invalid_requests", after)
    assert math.hypot(after["x_m"] - before["x_m"], after["y_m"] - before["y_m"]) <= .002
    assert abs(after["yaw_deg"] - before["yaw_deg"]) < .1
    print(f"Tous les essais directs ont réussi. Résultats : {path}")


if __name__ == "__main__":
    main()
