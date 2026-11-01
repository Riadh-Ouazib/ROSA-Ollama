"""ROSA avec un modèle Ollama local."""
import argparse
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import ChatOllama


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Instruction à donner à ROSA")
    args = parser.parse_args()
    load_dotenv(Path(__file__).with_name(".env"))

    if not shutil.which("ros2"):
        parser.exit(1, "ROS2 manque : installer ROS2 et charger son setup.bash avant de lancer ROSA.\n")
    try:
        import rclpy  # noqa: F401
    except ImportError:
        parser.exit(1, "rclpy manque : charger ROS2 et utiliser un Python compatible avec son installation.\n")

    from rosa import ROSA
    from robot_tools import get_robot_position, move_forward

    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
        temperature=0,
        num_predict=1024,
        client_kwargs={"timeout": 300.0},
    )
    agent = ROSA(ros_version=2, llm=llm, tools=[get_robot_position, move_forward],
                 streaming=False, verbose=True, max_iterations=6)
    answer = agent.invoke(args.query)
    print(answer)
    if answer.startswith("An error occurred:"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
