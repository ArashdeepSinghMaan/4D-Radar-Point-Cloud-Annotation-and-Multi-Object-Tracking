"""/radar/points -> /radar/filtered_points

Gating + outlier removal, then ego-motion estimation (odometry-gated Doppler RANSAC) and
compensation. The compensated radial velocity is appended as the `vr_comp` field.
"""
from __future__ import annotations

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

from radar4d.ego_motion import compensate, estimate_sensor_velocity_doppler, sensor_velocity_from_odometry
from radar4d.preprocessing import preprocess
from radar4d.types import EgoState

from .common import array_to_cloud, cloud_to_array, declare_config


class Preprocessor(Node):
    def __init__(self):
        super().__init__("radar_preprocessor")
        self.cfg = declare_config(self)
        self.ego = EgoState(0, 0, 0, 0, 0)
        self.rng = np.random.default_rng(0)
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(PointCloud2, "/radar/points", self.on_points, 10)
        self.pub = self.create_publisher(PointCloud2, "/radar/filtered_points", 10)

    def on_odom(self, msg: Odometry):
        self.ego.odom_speed = msg.twist.twist.linear.x
        self.ego.odom_yaw_rate = msg.twist.twist.angular.z

    def on_points(self, msg: PointCloud2):
        pts = cloud_to_array(msg)
        pts = pts[preprocess(pts, self.cfg["preprocessing"])]
        v_odom = sensor_velocity_from_odometry(self.ego, self.cfg["sensor"]["mount_xyz"], self.cfg["sensor"].get("mount_yaw", 0.0))
        src = self.cfg["ego_motion"]["source"]
        v_s = v_odom
        if src in ("doppler", "doppler_only"):
            est, _ = estimate_sensor_velocity_doppler(pts, self.cfg["ego_motion"], self.rng,
                                                       v_odom if src == "doppler" else None)
            if est is not None:
                v_s = est
        elif src == "none":
            v_s = None
        self.pub.publish(array_to_cloud(msg.header, pts, {"vr_comp": compensate(pts, v_s)}))


def main():
    rclpy.init()
    rclpy.spin(Preprocessor())


if __name__ == "__main__":
    main()
