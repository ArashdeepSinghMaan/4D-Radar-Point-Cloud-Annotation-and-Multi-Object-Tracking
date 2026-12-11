# One radar object candidate or track (mirrors struct RadarObject in the project spec)
uint32 id
uint8 class_id                # index into: Car Truck Bus Motorcycle Bicycle Pedestrian StaticObject Unknown
string class_name
geometry_msgs/Point position  # box centre, header.frame_id
geometry_msgs/Vector3 dimensions   # length, width, height
float64 yaw
geometry_msgs/Vector3 velocity     # ground velocity (tracks); zero for raw detections
float64 radial_velocity       # ego-compensated mean Doppler (m/s, + = receding)
float64 mean_rcs
float64 mean_snr
uint32 point_count
float64 confidence
bool is_dynamic
uint8 track_state             # 0 NEW 1 TENTATIVE 2 CONFIRMED 3 LOST (tracks only)
