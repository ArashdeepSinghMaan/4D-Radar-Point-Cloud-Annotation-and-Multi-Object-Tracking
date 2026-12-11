"""/radar/objects -> /radar/tracked_objects and /radar/markers (RViz)."""
from __future__ import annotations

import numpy as np
import rclpy
from radar4d_msgs.msg import RadarObject as RadarObjectMsg
from radar4d_msgs.msg import RadarObjectArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from radar4d.tracker import MultiObjectTracker, TrackState
from radar4d.types import CLASS_TO_ID, CLASSIFIER_CLASSES, RadarObject

from .common import declare_config, sensor_pose_from_tf

COLORS = {"Car": (0.35, 0.66, 1.0), "Truck": (0.7, 0.55, 1.0), "Bus": (1.0, 0.62, 0.35),
          "Motorcycle": (0.31, 0.82, 0.65), "Bicycle": (0.89, 0.89, 0.42), "Pedestrian": (1.0, 0.42, 0.6),
          "StaticObject": (0.6, 0.64, 0.71), "Unknown": (0.8, 0.8, 0.8)}


class Tracker(Node):
    def __init__(self):
        super().__init__("radar_tracker")
        self.cfg = declare_config(self)
        self.tracker = MultiObjectTracker(self.cfg["tracker"], 1.0 / self.cfg["sensor"]["frame_rate_hz"])
        self.declare_parameter("radar_frame", "radar_front")
        self.tf_buffer = Buffer(); self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(RadarObjectArray, "/radar/objects", self.on_objects, 10)
        self.pub = self.create_publisher(RadarObjectArray, "/radar/tracked_objects", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/radar/markers", 10)

    def on_objects(self, msg: RadarObjectArray):
        sp = sensor_pose_from_tf(self.tf_buffer, msg.header.frame_id, self.get_parameter("radar_frame").value,
                                 Time.from_msg(msg.header.stamp))
        if sp is None:
            return
        dets = []
        for m in msg.objects:
            probs = np.zeros(len(CLASSIFIER_CLASSES))
            probs[CLASSIFIER_CLASSES.index(m.class_name) if m.class_name in CLASSIFIER_CLASSES else 0] = m.confidence
            probs[CLASSIFIER_CLASSES.index("Background")] = 1 - m.confidence
            dets.append(RadarObject(
                id=m.id, class_id=m.class_id, position=np.array([m.position.x, m.position.y, m.position.z]),
                centroid=np.array([m.position.x, m.position.y, m.position.z]),
                dimensions=np.array([m.dimensions.x, m.dimensions.y, m.dimensions.z]), yaw=m.yaw,
                radial_velocity=m.radial_velocity, los=np.array([m.velocity.x, m.velocity.y]),
                mean_rcs=m.mean_rcs, mean_snr=m.mean_snr, point_count=m.point_count, confidence=m.confidence,
                timestamp=msg.header.stamp.sec, is_dynamic=m.is_dynamic, class_probs=probs))
        tracks = self.tracker.update(dets, np.array([sp.x, sp.y]))
        out = RadarObjectArray(header=msg.header)
        markers = MarkerArray()
        clear = Marker(); clear.action = Marker.DELETEALL; markers.markers.append(clear)
        for t in tracks:
            m = RadarObjectMsg()
            m.id = t.id; m.class_name = t.cls; m.class_id = CLASS_TO_ID.get(t.cls, 7)
            m.position.x, m.position.y, m.position.z = t.x, t.y, t.z
            m.dimensions.x, m.dimensions.y, m.dimensions.z = t.length, t.width, t.height
            m.yaw = t.yaw; m.velocity.x, m.velocity.y = t.vx, t.vy
            m.confidence = t.confidence; m.is_dynamic = t.is_dynamic
            m.track_state = TrackState[t.state].value
            out.objects.append(m)
            box = Marker(header=msg.header, ns="tracks", id=t.id, type=Marker.CUBE, action=Marker.ADD)
            box.pose.position.x, box.pose.position.y, box.pose.position.z = t.x, t.y, t.z
            box.pose.orientation.z, box.pose.orientation.w = np.sin(t.yaw / 2), np.cos(t.yaw / 2)
            box.scale.x, box.scale.y, box.scale.z = t.length, t.width, t.height
            r, g, b = COLORS.get(t.cls, (0.8, 0.8, 0.8))
            box.color.r, box.color.g, box.color.b, box.color.a = r, g, b, 0.45
            box.lifetime = Duration(seconds=0.3).to_msg()
            label = Marker(header=msg.header, ns="labels", id=t.id, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            label.pose.position.x, label.pose.position.y, label.pose.position.z = t.x, t.y, t.z + t.height
            label.scale.z = 0.8; label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f"{t.id} {t.cls} {np.hypot(t.vx, t.vy):.1f} m/s"
            label.lifetime = box.lifetime
            markers.markers += [box, label]
        self.pub.publish(out)
        self.pub_markers.publish(markers)


def main():
    rclpy.init()
    rclpy.spin(Tracker())


if __name__ == "__main__":
    main()
