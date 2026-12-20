from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
from launch.conditions import IfCondition

def generate_launch_description():
    config = PathJoinSubstitution([FindPackageShare("ace_ros"), "config", "ace.yaml"])
    return LaunchDescription([
        DeclareLaunchArgument("source", default_value="command"),
        DeclareLaunchArgument("command", default_value="python.exe -m ace_vision --index 0 --ball-m 0.057 --f-px 587"),
        DeclareLaunchArgument("no_llm", default_value="false"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("rviz", default_value="false"),

        Node(package="ace_ros", executable="vision", name="vision", output="screen", 
             parameters=[config, {"source": LaunchConfiguration("source"),
                                  "command": LaunchConfiguration("command")}]),
        Node(package="ace_ros", executable="brain", name="brain", output="screen",
             parameters=[config, {"no_llm": LaunchConfiguration("no_llm"), 
                                  "seed": LaunchConfiguration("seed")}]),
        Node(package="ace_eye_sim", executable="eye_sim", output="screen"),
        Node(package="tf2_ros", executable="static_transform_publisher",
            arguments=["--y", "0.03", "--frame-id", "eye_gaze", "--child-frame-id", "left_eye"]),
        Node(package="rviz2", executable="rviz2",
            arguments=["-d", PathJoinSubstitution([FindPackageShare("ace_ros"), "rviz", "ace.rviz"])],
            condition=IfCondition(LaunchConfiguration("rviz"))),


    ])
