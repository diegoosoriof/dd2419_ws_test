
# Run sanity check

```bash
pixi run ros2 launch robp_launch mobile_check.launch.py
pixi run ros2 run sanity_check teleop_velocity_cmd
```

# Record rosbag

```bash

pixi run ros2 bag record -o bags/sanity_check /lidar/scan /odom /phidgets/motor/duty_cycles /phidgets/motor/encoders /realsense/depth/color/points /realsense/depth/camera_info /phidgets/imu/data_raw /tf_static /tf

scp -r sneezy@172.20.10.2:/home/sneezy/dd2419_ws_test/bags/sanity_check .


```

# Check a recorded bag (offline)

Checks topic rates, encoders/IMU/odometry, lidar and RealSense, and accumulates both sensors with the odometry. Writes `report.md` + figures to `<bag>/report`.

```bash
pixi run python scripts/check_sanity_bag.py bags/sneezy/sanity_check --hall-width 2.0
```