# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ROS 2 **Jazzy** workspace for the KTH DD2419 robotics course (mobile robot with Phidgets motors/IMU, RPLidar, RealSense, a Hiwonder 6-servo arm and an arm USB camera). There is **no colcon build**: the whole workspace is managed by [Pixi](https://pixi.sh) using the `pixi-build` preview feature. Every ROS package listed in the root `pixi.toml` is built as a conda package by the `pixi-build-ros` backend and installed into the Pixi environment (`.pixi/`). ROS itself comes from the RoboStack (`robostack-jazzy`) channel.

## Commands

```bash
git submodule update --init --recursive   # third-party drivers are submodules (aruco_ros, librealsense, realsense-ros, rplidar_ros, phidgets_drivers)
pixi install                              # resolve deps + build all workspace packages (this is what CI runs)
pixi shell                                # shell with ROS sourced; or prefix any command with `pixi run`

pixi run ros2 run odometry odometry       # run a single node
pixi run ros2 launch robp_launch mobile_check.launch.py   # phidgets + odometry + static TFs

# Hardware tasks defined in pixi.toml
pixi run install_udev_rules   # once per machine; creates /dev/rplidar, /dev/hiwonder_arm, /dev/arm_camera symlinks
pixi run phidgets | lidar | realsense | arm | arm_camera
pixi run foxglove_server      # foxglove bridge on port 8765
pixi run flash_arm            # build + upload ESP32 arm firmware (PlatformIO/Projects/dd2419)
```

Tests: Python packages only carry the ament boilerplate linters (`test/test_flake8.py`, `test_pep257.py`, `test_copyright.py`). Run one with e.g. `pixi run python -m pytest src/odometry/test/test_flake8.py`. There are no functional tests. CI (`.github/workflows/pixi-ci.yml`) only checks that `pixi install` succeeds on Linux and macOS (Windows is disabled until a Pixi fix lands).

## How the build works (important when adding/changing packages)

- Each workspace package has its **own `pixi.toml`** declaring `pixi-build-ros` as the backend. Dependencies come from `package.xml`. Dependencies on *other workspace packages* that are not on conda must also be listed by `path` in that package's `pixi.toml` (see `src/robp_arm/pixi.toml` and `src/robp_phidgets/pixi.toml`, which point to `../robp_interfaces` and `../phidgets_drivers/...`).
- A package is only built if the root `pixi.toml` lists it, as `ros-jazzy-<name-with-dashes> = { path = "src/<dir>" }`. Packages that are commented out there (`aruco_ros`, `display_markers`, `robp_boot_camp_launch`) are **not** installed, so `ros2 run` won't find them.
- Hardware-only packages (`realsense2_camera`, `rplidar_ros`, `robp_arm`, `robp_phidgets`, `usb_cam`, `foxglove_bridge`, `platformio`) live under `[target.linux-64.dependencies]`. macOS/Windows get only the core and boot-camp packages.
- `[package.build.config] extra-input-globs` in each package's `pixi.toml` controls which file changes cause a rebuild. If you add a new kind of file (e.g. a `config/*.yaml` or new launch type), add its glob there **and** install it via `data_files` in `setup.py` (see `src/odometry/setup.py` for `config/`, and `src/robp_launch/setup.py`, where only files matching `*launch.[pxy][yma]*` are installed).
- Environment set on activation: `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`, `ROS_DOMAIN_ID=0` (meant to be changed to the group number).

## Architecture / data flow

- **`robp_interfaces`**: custom msgs in `msgs/` (not `msg/`): `DutyCycles`, `Encoders`, `ArmControl`, `ArmFeedback`.
- **`robp_phidgets`** (C++): motor and IMU driver, launched in namespace `phidgets`. It publishes `/phidgets/motor/encoders` (`Encoders`) and `/phidgets/imu/data_raw` (`Imu`), and subscribes to `/phidgets/motor/duty_cycles` (`DutyCycles`, values in [-1, 1]).
- **`odometry`** (Python): differential-drive odometry from encoders. In `mode: imu` (default, `config/odometry.yaml`), yaw comes from the IMU through a thread-safe interpolation buffer, and the encoder callback blocks until IMU data covers its timestamp. It uses a `MultiThreadedExecutor` with separate callback groups. It publishes `/odom`, optionally `/path`, and the TF `odom -> base_link`.
- **`robp_launch`**: YAML launch files for each sensor (these hold the device params) plus `static_transforms.launch.py`. That file sets the `map -> odom` transform from the `S` (start) row of `workspaces/workspace_1/map.csv`, read **relative to the current working directory** (cm converted to m). It also sets the `base_link ->` sensor/arm transforms; the arm transform values are estimates. It must not publish `odom -> base_link`: the `odometry` node owns that transform.
- **Arm stack**: the `robp_arm` Python node talks a custom binary serial protocol (115200 baud, `/dev/hiwonder_arm`) to the ESP32 firmware in `PlatformIO/Projects/dd2419/src/main.cpp`, which drives LX-16A servos. It sends an action byte (bit flags: 0b100 reset, 0b010 request feedback, 0b001 new command, followed by 6×float32 positions and 6×uint16 times), then reads the reply framed by `BEGIN FEEDBACK` … `END FEEDBACK`. Topics are `/arm/control`, `/arm/feedback` and `/arm/reset`. Servo limits and initial poses are set in the firmware's `config` array and mirrored in the `ArmControl.msg` defaults, so change both together.
- **`interfaces`**: project-level msgs/srvs, kept name-compatible with the team's other workspace (`dd2419_ws_happy_wheels`): `VelocityCommand` (header + `Twist` + `duration`), `VelocityCommandArray`, `DefaultSrvInt`. Put project-specific messages here, not in the course's `robp_interfaces`.
- **`sanity_check`** (Python): `wheel_controller` turns `/velocity_command` / `/velocity_command_array` into `/phidgets/motor/duty_cycles`. Each command is held for its `duration`, timed from the header stamp (or from arrival if the stamp is zero), and the robot stops after the last one. It provides `/wheel_controller/{activate,cancel}` services and sends a stop on Ctrl-C. The open-loop conversion `duty = wheel_vel / (duty_scale * wheel_radius)` is set by params `base_width`, `wheel_radius`, `duty_scale` and `rate_hz`. `teleop_velocity_cmd` is a WASD/QE keyboard teleop that publishes `VelocityCommand` and needs an interactive TTY. `robp_launch mobile_check.launch.py` starts both. Because launch gives nodes no stdin, the teleop opens in its own `gnome-terminal --wait` window and is pkill'd on launch shutdown. Use `teleop:=false` when there's no display, e.g. over SSH.
- **Boot-camp exercises**: `learning_tf2_py` (tf2 timing/threading/interpolation examples), `detection` (point-cloud filter `/camera/depth/color/points -> .../ds_points`), `display_markers`.
