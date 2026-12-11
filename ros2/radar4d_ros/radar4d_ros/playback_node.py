"""radar_driver stand-in: replays a sequence from the radar4d dataset.

Publishes /radar/points (PointCloud2), /odom (nav_msgs/Odometry), TF odom->base_link and the
static base_link->radar_front transform from calibration/radar.yaml.
"""
from __future__ import annotations

import math
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from rclpy.node import Node
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from radar4d.dataset import load_sequence

from .common import array_to_cloud


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


class Playback(Node):
    def __init__(self):
        super().__init__("radar_playback")
        self.declare_parameter("dataset", "data/dataset")
        self.declare_parameter("sequence", "sequence_011")
        self.declare_parameter("rate", 1.0)
        self.declare_parameter("loop", True)
        root = Path(self.get_parameter("dataset").value)
        seq = self.get_parameter("sequence").value
        self.frames = load_sequence(root / "sequences" / seq)
        calib = yaml.safe_load(open(root / "calibration" / "radar.yaml"))
        self.radar_frame = calib["frame_id"]
        self.pub = self.create_publisher(PointCloud2, "/radar/points", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        st = TransformStamped()
        st.header.frame_id = calib["parent_frame"]; st.child_frame_id = self.radar_frame
        st.transform.translation.x = calib["translation"]["x"]
        st.transform.translation.y = calib["translation"]["y"]
        st.transform.translation.z = calib["translation"]["z"]
        q = yaw_quat(calib["rotation_rpy"][2])
        st.transform.rotation.x, st.transform.rotation.y, st.transform.rotation.z, st.transform.rotation.w = q
        self.static_tf = StaticTransformBroadcaster(self)
        self.static_tf.sendTransform(st)
        self.k = 0
        period = 1.0 / (calib["frame_rate_hz"] * self.get_parameter("rate").value)
        self.timer = self.create_timer(period, self.tick)
        self.get_logger().info(f"replaying {seq}: {len(self.frames)} frames")

    def tick(self):
        if self.k >= len(self.frames):
            if not self.get_parameter("loop").value:
                return
            self.k = 0
        f = self.frames[self.k]; self.k += 1
        now = self.get_clock().now().to_msg()
        t = TransformStamped()
        t.header.stamp = now; t.header.frame_id = "odom"; t.child_frame_id = "base_link"
        t.transform.translation.x, t.transform.translation.y = f.ego.x, f.ego.y
        q = yaw_quat(f.ego.yaw)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        self.tf.sendTransform(t)
        od = Odometry()
        od.header.stamp = now; od.header.frame_id = "odom"; od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = f.ego.x, f.ego.y
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = q[2], q[3]
        od.twist.twist.linear.x = f.ego.odom_speed
        od.twist.twist.angular.z = f.ego.odom_yaw_rate
        self.odom_pub.publish(od)
        self.pub.publish(array_to_cloud(Header(stamp=now, frame_id=self.radar_frame), f.points))


def main():
    rclpy.init()
    rclpy.spin(Playback())


if __name__ == "__main__":
    main()
