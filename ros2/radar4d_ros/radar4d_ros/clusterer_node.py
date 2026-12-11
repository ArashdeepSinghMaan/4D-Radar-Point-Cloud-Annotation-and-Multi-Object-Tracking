"""/radar/filtered_points -> /radar/clusters (cloud with cluster_id) and /radar/objects."""
from __future__ import annotations

import rclpy
from radar4d_msgs.msg import RadarObject as RadarObjectMsg
from radar4d_msgs.msg import RadarObjectArray
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener

from radar4d.clustering import cluster
from radar4d.objects import ObjectClassifier, build_objects
from radar4d.types import CLASSIFIER_CLASSES

from .common import array_to_cloud, class_name, cloud_to_array, declare_config, sensor_pose_from_tf


class Clusterer(Node):
    def __init__(self):
        super().__init__("radar_clusterer")
        self.cfg = declare_config(self)
        self.declare_parameter("classifier", "")
        self.declare_parameter("world_frame", "odom")
        path = self.get_parameter("classifier").value
        self.clf = ObjectClassifier.load(path) if path else None
        self.world = self.get_parameter("world_frame").value
        self.tf_buffer = Buffer(); self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PointCloud2, "/radar/filtered_points", self.on_points, 10)
        self.pub_clusters = self.create_publisher(PointCloud2, "/radar/clusters", 10)
        self.pub_objects = self.create_publisher(RadarObjectArray, "/radar/objects", 10)

    def on_points(self, msg: PointCloud2):
        pts, extra = cloud_to_array(msg, extra=("vr_comp",))
        vr = extra["vr_comp"]
        sp = sensor_pose_from_tf(self.tf_buffer, self.world, msg.header.frame_id, Time.from_msg(msg.header.stamp))
        if sp is None:
            self.get_logger().warn("no TF yet", throttle_duration_sec=2.0)
            return
        labels = cluster(pts, vr, self.cfg["clustering"])
        self.pub_clusters.publish(array_to_cloud(msg.header, pts, {"vr_comp": vr, "cluster_id": labels}))
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        objs = build_objects(pts, vr, labels, sp, t, self.cfg["objects"], self.cfg["ego_motion"]["static_threshold"], self.clf)
        bg = CLASSIFIER_CLASSES.index("Background")
        out = RadarObjectArray(header=Header(stamp=msg.header.stamp, frame_id=self.world))
        for o in objs:
            if o.class_probs is not None and o.class_probs[bg] >= self.cfg["objects"]["background_reject_prob"]:
                continue
            m = RadarObjectMsg()
            m.id = int(o.id); m.class_id = int(o.class_id); m.class_name = class_name(o.class_id)
            m.position.x, m.position.y, m.position.z = map(float, o.position)
            m.dimensions.x, m.dimensions.y, m.dimensions.z = map(float, o.dimensions)
            m.yaw = float(o.yaw); m.radial_velocity = float(o.radial_velocity)
            m.velocity.x, m.velocity.y = float(o.los[0]), float(o.los[1])   # raw detections carry the LOS here
            m.mean_rcs = float(o.mean_rcs); m.mean_snr = float(o.mean_snr); m.point_count = int(o.point_count)
            m.confidence = float(o.confidence); m.is_dynamic = bool(o.is_dynamic)
            out.objects.append(m)
        self.pub_objects.publish(out)


def main():
    rclpy.init()
    rclpy.spin(Clusterer())


if __name__ == "__main__":
    main()
