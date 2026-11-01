"""TurtleBot3 Burger : Gazebo sans fenêtre, avec les launch files ROBOTIS."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    robot = Path(get_package_share_directory("turtlebot3_gazebo"))
    gazebo = Path(get_package_share_directory("ros_gz_sim"))

    def include(path, **arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(path)),
            launch_arguments=arguments.items(),
        )

    return LaunchDescription([
        SetEnvironmentVariable("TURTLEBOT3_MODEL", "burger"),
        SetEnvironmentVariable("LIBGL_ALWAYS_SOFTWARE", "1"),
        SetEnvironmentVariable("EGL_PLATFORM", "surfaceless"),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(robot / "models")),
        include(
            gazebo / "launch/gz_sim.launch.py",
            gz_args=f"-r -s --headless-rendering {robot / 'worlds/turtlebot3_world.world'}",
            on_exit_shutdown="true",
        ),
        include(robot / "launch/robot_state_publisher.launch.py", use_sim_time="true"),
        include(robot / "launch/spawn_turtlebot3.launch.py", x_pose="-2.0", y_pose="-0.5"),
    ])
