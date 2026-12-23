
# Run sanity check

```bash
pixi run ros2 launch robp_launch mobile_check.launch.py
pixi run ros2 run sanity_check teleop_velocity_cmd
```

# Record rosbag

```bash

pixi run ros2 bag record -o bags/sanity_check /lidar/scan /odom /phidgets/motor/duty_cycles /phidgets/motor/encoders /realsense/depth/color/points /realsense/depth/camera_info /phidgets/imu/data_raw /tf_static /tf


```