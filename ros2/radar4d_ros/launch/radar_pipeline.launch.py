"""ros2 launch radar4d_ros radar_pipeline.launch.py dataset:=/path/to/data/dataset sequence:=sequence_011 classifier:=/path/to/results/classifier.pkl"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("radar4d_ros"), "config", "radar4d.yaml")
    args = [DeclareLaunchArgument("dataset", default_value="data/dataset"),
            DeclareLaunchArgument("sequence", default_value="sequence_011"),
            DeclareLaunchArgument("classifier", default_value=""),
            DeclareLaunchArgument("config_file", default_value=cfg)]
    common = {"config_file": LaunchConfiguration("config_file")}
    return LaunchDescription(args + [
        Node(package="radar4d_ros", executable="radar_playback", name="radar_driver",
             parameters=[{"dataset": LaunchConfiguration("dataset"), "sequence": LaunchConfiguration("sequence")}]),
        Node(package="radar4d_ros", executable="radar_preprocessor", parameters=[common]),
        Node(package="radar4d_ros", executable="radar_clusterer",
             parameters=[common, {"classifier": LaunchConfiguration("classifier")}]),
        Node(package="radar4d_ros", executable="radar_tracker", parameters=[common]),
    ])
