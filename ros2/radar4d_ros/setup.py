from setuptools import setup

package_name = "radar4d_ros"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/radar_pipeline.launch.py"]),
        ("share/" + package_name + "/config", ["config/radar4d.yaml"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "radar_playback = radar4d_ros.playback_node:main",
        "radar_preprocessor = radar4d_ros.preprocessor_node:main",
        "radar_clusterer = radar4d_ros.clusterer_node:main",
        "radar_tracker = radar4d_ros.tracker_node:main",
    ]},
)
