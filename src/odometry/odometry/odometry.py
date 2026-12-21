#!/usr/bin/env python
"""Wheel-encoder odometry node with optional IMU yaw fusion.

Two operating modes are supported:
- encoder: yaw is integrated from wheel differential motion.
- imu: yaw and yaw-rate come from an IMU-driven interpolation buffer.
"""

import numpy as np
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped, PoseStamped
from sensor_msgs.msg import Imu
from nav_msgs.msg import Path, Odometry
from robp_interfaces.msg import Encoders
from scipy.spatial.transform import Rotation
from tf_transformations import quaternion_from_euler
import threading
import time



class MovingAverage:
    """Fixed-size moving average for IMU angular velocity smoothing."""

    def __init__(self, window_size):

        self.M = window_size
        self.buffer = deque(maxlen=window_size)

    def update(self, x):
        self.buffer.append(x)
    
    def get_val(self):
        return sum(self.buffer) / len(self.buffer)

class ThetaBuffer:
    """Thread-safe time buffer for yaw/yaw-rate with linear interpolation."""

    NO_PROBLEM = 0
    OTHER_PROBLEM = 1
    PAST_TIME_PROBLEM = 2

    def __init__(self, max_size=2000):
        self.times = deque(maxlen=max_size)
        self.thetas = deque(maxlen=max_size)
        self.omegas = deque(maxlen=max_size)

        self.lock_theta_buffer = threading.Lock()

    def add(self, t, theta, omega):
        # wrap safely to [-pi, pi]
        theta = np.arctan2(np.sin(theta), np.cos(theta))

        with self.lock_theta_buffer:
            self.times.append(t)
            self.thetas.append(theta)
            self.omegas.append(omega)

    def interpolate_sync(self, t_query):
        # Block encoder processing until IMU data covers t_query.

        while True:
            with self.lock_theta_buffer:
                log, theta, omega = self.interpolate(t_query)

            if log == ThetaBuffer.NO_PROBLEM:
                return True, theta, omega 

            if log == ThetaBuffer.PAST_TIME_PROBLEM:
                return False, 0, 0

            # wait for more IMU samples
            time.sleep(0.001)

    def interpolate(self, t_query):

        if len(self.times) < 2:
            return ThetaBuffer.OTHER_PROBLEM, 0, 0

        # Convert deques to arrays once while holding the lock.
        times = np.array(self.times)

        if t_query < times[0]:
            return ThetaBuffer.PAST_TIME_PROBLEM, 0, 0

        if t_query > times[-1]:
            return ThetaBuffer.OTHER_PROBLEM, 0, 0

        thetas = np.array(self.thetas)
        omegas = np.array(self.omegas)

        # Find interpolation segment [i, i+1] such that times[i] <= t_query.
        i = np.searchsorted(times, t_query) - 1

        # Edge case: exactly first element
        if i < 0:
            i = 0

        t0, t1 = times[i], times[i + 1]
        th0, th1 = thetas[i], thetas[i + 1]
        omega0, omega1 = omegas[i], omegas[i + 1]

        alpha = (t_query - t0) / (t1 - t0)

        # Interpolate yaw on the shortest angular arc to avoid wrap jumps.
        d = np.arctan2(np.sin(th1 - th0), np.cos(th1 - th0))
        theta_interp = th0 + alpha * d
        omega_interp = omega0 + alpha * (omega1 - omega0)

        return ThetaBuffer.NO_PROBLEM, theta_interp, omega_interp

    def get_last_value(self):
        with self.lock_theta_buffer:
            if len(self.thetas) == 0:
                return None
            return self.thetas[-1]


class OdometryNode(Node):


    def __init__(self):
        super().__init__('odometry')

        self.add_parameters()

        # Creation of callback groups
        # IMU and encoder callbacks can run concurrently; each group is serialized.
        imu_callback_gp = MutuallyExclusiveCallbackGroup()
        encoder_callback_gp = MutuallyExclusiveCallbackGroup()

        # Initialize the broadcasters
        self.tf_broadcaster = TransformBroadcaster(self)

        # Initialize Publishers
        self.odom_publisher = self.create_publisher(Odometry, '/odom', 10)

        if self.enable_path_verbose:
            self.get_logger().info("Enabling path verbosing")
            self.get_logger().warn("Warning, path vector unbounded, it can grow infinitely")
            self.path_pub = self.create_publisher(Path, '/path', 10)
            self.path = Path()
        
        # Create subcriptions
        self.create_subscription(
            Encoders, '/phidgets/motor/encoders', self.encoder_callback, 10, callback_group=encoder_callback_gp)

        if self.enable_imu:
            self.get_logger().info("Enabling imu mode")
            self.create_subscription(Imu, '/phidgets/imu/data_raw', self.imu_callback, 10, callback_group=imu_callback_gp)
        
        # Pose state in odom frame.
        self.x = 0
        self.y = 0
        self.theta = 0
        self.last_time_enc = None

        if self.enable_imu:
            # Auxiliary state for IMU-based yaw integration/interpolation.
            self.w_imu_moving_avg = MovingAverage(window_size=self.moving_avg_window_size)
            self.theta_buffer = ThetaBuffer(max_size=self.max_size_theta_buffer)
            self.last_time_imu = None



    def add_parameters(self):

        # Declare parameters with defaults (overridable from launch/CLI).
        self.declare_parameter('mode', "imu")
        self.declare_parameter("enable_path_verbose", False)
        self.declare_parameter("disable_delta_tick_use", True)
        self.declare_parameter("robot_dynamic.wheel_radius", 0.0475)
        self.declare_parameter("robot_dynamic.base", 3.14674980e-01)
        self.declare_parameter("robot_dynamic.ticks_per_rev", 3072)
        self.declare_parameter('imu_angle_estimation.moving_avg_window_size', 12)
        self.declare_parameter('imu_angle_estimation.max_size_theta_buffer', 100)


        mode = self.get_parameter('mode').value
        self.enable_path_verbose = self.get_parameter('enable_path_verbose').value
        self.disable_delta_tick_use = self.get_parameter('disable_delta_tick_use').value
        self.wheel_radius = self.get_parameter('robot_dynamic.wheel_radius').value
        self.base = self.get_parameter('robot_dynamic.base').value
        self.ticks_per_rev = self.get_parameter('robot_dynamic.ticks_per_rev').value
        self.moving_avg_window_size = self.get_parameter('imu_angle_estimation.moving_avg_window_size').value
        self.max_size_theta_buffer = self.get_parameter('imu_angle_estimation.max_size_theta_buffer').value

        assert mode in ["imu", "encoder"]
        self.enable_imu = mode == "imu"
        assert self.wheel_radius > 0
        assert self.base > 0
        assert self.ticks_per_rev > 0
        assert self.moving_avg_window_size > 0
        assert self.max_size_theta_buffer > 0

        self.distance_per_tick = 2 * np.pi * self.wheel_radius / self.ticks_per_rev
        # distance_per_tick maps raw encoder delta ticks to traveled meters.

        self.get_logger().info(f"Param mode: {mode}")
        self.get_logger().info(f"Param enable_path_verbose: {self.enable_path_verbose}")
        self.get_logger().info(f"Param disable_delta_tick_use: {self.disable_delta_tick_use}")
        self.get_logger().info(f"Param wheel_radius: {self.wheel_radius}")
        self.get_logger().info(f"Param base: {self.base}")
        self.get_logger().info(f"Param ticks_per_rev: {self.ticks_per_rev}")
        self.get_logger().info(f"Param moving_avg_window_size: {self.moving_avg_window_size}")
        self.get_logger().info(f"Param max_size_theta_buffer: {self.max_size_theta_buffer}")


    def send_odom(self, x, y, theta, v, w, timestamp):
        """Publish TF + Odometry (+ Path when enabled) for a single state sample."""

        # Broadcast new odometry
        self.broadcast_transform(timestamp, x, y, theta)

        if self.enable_path_verbose:
            # Publish the Path (for visual trail)
            self.publish_path(timestamp, x, y, theta)

        # Publish the Odometry Topic (for system data)
        self.publish_odometry_msg(timestamp, x, y, theta, v, w)


    def publish_odometry_msg(self, stamp, x, y, yaw, v_lin, v_ang):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'

        # Pose
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        q = quaternion_from_euler(0.0, 0.0, yaw)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        # Twist
        odom.twist.twist.linear.x = v_lin
        odom.twist.twist.angular.z = v_ang

        self.odom_publisher.publish(odom)

    def publish_path(self, stamp, x, y, yaw):
        """Takes a 2D pose appends it to the path and publishes the whole path.

        Keyword arguments:
        stamp -- timestamp of the transform
        x -- x coordinate of the 2D pose
        y -- y coordinate of the 2D pose
        yaw -- yaw of the 2D pose (in radians)
        """
        path_msg = self.path
        path_msg.header.stamp = stamp
        path_msg.header.frame_id = 'odom'

        pose = PoseStamped()
        pose.header = path_msg.header

        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.01  # 1 cm up so it will be above ground level

        q = quaternion_from_euler(0.0, 0.0, yaw)
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]

        path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)


    def broadcast_transform(self, stamp, x, y, yaw):
        """Takes a 2D pose and broadcasts it as a ROS transform.

        Broadcasts a 3D transform with z, roll, and pitch all zero. 
        The transform is stamped with the current time and is between the frames 'odom' -> 'base_link'.

        Keyword arguments:
        stamp -- timestamp of the transform
        x -- x coordinate of the 2D pose
        y -- y coordinate of the 2D pose
        yaw -- yaw of the 2D pose (in radians)
        """

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'

        # The robot only exists in 2D, thus we set x and y translation
        # coordinates and set the z coordinate to 0
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = 0.0

        # For the same reason, the robot can only rotate around one axis
        # and this why we set rotation in x and y to 0 and obtain
        # rotation in z axis from the message
        q = quaternion_from_euler(0.0, 0.0, yaw)
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]

        # Send the transformation
        self.tf_broadcaster.sendTransform(t)

    def encoder_callback(self, msg:Encoders):
        """Propagate pose with encoder distance and heading from selected mode."""

        time_in_seconds = self.get_time(msg.header.stamp)

        if self.last_time_enc is None:
            self.last_time_enc = time_in_seconds

            self.last_encoder_left = msg.encoder_left
            self.last_encoder_right = msg.encoder_right
            return

        if self.disable_delta_tick_use:
            delta_ticks_left = msg.encoder_left - self.last_encoder_left
            delta_ticks_right = msg.encoder_right - self.last_encoder_right

        else:
            delta_ticks_left = msg.delta_encoder_left
            delta_ticks_right = msg.delta_encoder_right

        d_left = delta_ticks_left * self.distance_per_tick
        d_right = delta_ticks_right * self.distance_per_tick

        # Differential-drive incremental kinematics.
        d_center = (d_right + d_left) / 2.0
        d_theta = (d_right - d_left) / self.base

        
        dt = time_in_seconds - self.last_time_enc 

        if dt <= 0:
            self.get_logger().warn("Negative delta time in encoder callback")
            self.last_time_enc = time_in_seconds
            return

        if self.disable_delta_tick_use:
            self.last_encoder_left = msg.encoder_left
            self.last_encoder_right = msg.encoder_right

        if self.enable_imu:
            # Time-align yaw/yaw-rate from the IMU buffer to this encoder stamp.
            cond, new_theta, angular_velocity = self.theta_buffer.interpolate_sync(time_in_seconds)
            if not cond:
                self.get_logger().warn("Theta interpolation invalid, skipping encoder measurement")
                self.last_time_enc = time_in_seconds
                return
        
        else:
            new_theta = self.theta + d_theta
            angular_velocity = d_theta / dt
        
        linear_velocity = d_center / dt

        # Position integration uses the previous heading over this increment.
        self.x += d_center * np.cos(self.theta)
        self.y += d_center * np.sin(self.theta)
        self.theta = new_theta

        self.send_odom(self.x, self.y, self.theta, linear_velocity, angular_velocity, msg.header.stamp)
        self.last_time_enc = time_in_seconds



    def imu_callback(self, msg:Imu):
        """Integrate IMU yaw-rate and push timestamped yaw samples to ThetaBuffer."""

        time_in_seconds = self.get_time(msg.header.stamp)

        # Quaternion from IMU
        r = Rotation.from_quat([
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w
        ])

        # Angular velocity in body frame
        omega_body = np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ])

        # Rotate gyro vector to world frame and use -Z as planar yaw rate.
        # The minus sign follows this project's frame/sign convention.
        angular_velocity = -r.apply(omega_body)[2]
        self.w_imu_moving_avg.update(angular_velocity)
        
        filtered_angular_velocity = self.w_imu_moving_avg.get_val()

        # First IMU sample initializes integration state.
        if self.last_time_imu is None:
            self.last_time_imu = time_in_seconds
            self.theta_buffer.add(t=time_in_seconds, theta=self.theta, omega=filtered_angular_velocity)
            return

        # Integrate yaw with filtered yaw-rate.
        delta_t = time_in_seconds - self.last_time_imu

        if delta_t < 0:
            self.get_logger().warn(f"Delta t is a negative angle: {delta_t}")

        theta = self.theta_buffer.get_last_value() + delta_t * filtered_angular_velocity
        self.last_time_imu = time_in_seconds
        self.theta_buffer.add(t=time_in_seconds, theta=theta, omega=filtered_angular_velocity)


    def get_time(self, stamp):
        """
        Convert stamp to seconds 
        """

        t = Time.from_msg(stamp)
        return t.nanoseconds * 1e-9



def main():
    rclpy.init()
    node = OdometryNode()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()  
    except KeyboardInterrupt:
        pass

    rclpy.shutdown()


if __name__ == '__main__':
    main()


