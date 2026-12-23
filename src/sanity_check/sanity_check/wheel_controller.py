#!/usr/bin/env python
"""Translate velocity commands (v, w) into wheel duty cycles.

Python port of the happy_wheels wheel_controller (C++), PID disabled.

Subscribes:
  /velocity_command        interfaces/VelocityCommand       (single command)
  /velocity_command_array  interfaces/VelocityCommandArray  (sequence executed in order)
Publishes:
  /phidgets/motor/duty_cycles  robp_interfaces/DutyCycles
Services:
  /wheel_controller/activate   interfaces/DefaultSrvInt
  /wheel_controller/cancel     interfaces/DefaultSrvInt  (stops the robot)

Each command is held for its `duration`, counted from the message header stamp
(or from reception time if the stamp is zero). When the last command expires
the robot is stopped.
"""

import signal
import threading

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time

from interfaces.msg import VelocityCommand, VelocityCommandArray
from interfaces.srv import DefaultSrvInt
from robp_interfaces.msg import DutyCycles


def clamp(value, lo=-1.0, hi=1.0):
    return max(lo, min(hi, value))


class WheelController(Node):

    def __init__(self):
        super().__init__('wheel_controller')

        self.declare_parameter('base_width', 0.3)
        self.declare_parameter('wheel_radius', 0.04921)
        # Empirical scaling from velocity [m/s] to duty cycle, as in the C++ node:
        # duty = wheel_velocity / (duty_scale * wheel_radius)
        self.declare_parameter('duty_scale', 10.0)
        self.declare_parameter('rate_hz', 100.0)

        self.base_width = self.get_parameter('base_width').value
        self.wheel_radius = self.get_parameter('wheel_radius').value
        self.duty_scale = self.get_parameter('duty_scale').value
        rate_hz = self.get_parameter('rate_hz').value

        common_group = MutuallyExclusiveCallbackGroup()
        command_group = MutuallyExclusiveCallbackGroup()

        self.lock = threading.Lock()
        self.is_active = True
        self.command_received = False
        self.commands = []          # list of (v, w, Duration)
        self.index = 0
        self.command_start = Time(clock_type=self.get_clock().clock_type)

        self.pub = self.create_publisher(DutyCycles, '/phidgets/motor/duty_cycles', 10)

        self.create_service(DefaultSrvInt, '/wheel_controller/activate',
                            self.activate_callback, callback_group=common_group)
        self.create_service(DefaultSrvInt, '/wheel_controller/cancel',
                            self.cancel_callback, callback_group=common_group)

        self.create_subscription(VelocityCommand, '/velocity_command',
                                 self.velocity_command_callback, 10,
                                 callback_group=command_group)
        self.create_subscription(VelocityCommandArray, '/velocity_command_array',
                                 self.velocity_command_array_callback, 10,
                                 callback_group=command_group)

        self.create_timer(1.0 / rate_hz, self.timer_callback, callback_group=common_group)

    # ------------------------------------------------------------------ commands

    def _start_time(self, header):
        stamp = Time.from_msg(header.stamp, clock_type=self.get_clock().clock_type)
        if stamp.nanoseconds == 0:
            return self.get_clock().now()
        return stamp

    def _set_commands(self, commands, header):
        with self.lock:
            self.commands = commands
            self.index = 0
            self.command_start = self._start_time(header)
            self.command_received = len(commands) > 0

    def velocity_command_callback(self, msg: VelocityCommand):
        if not self.is_active:
            return
        self._set_commands(
            [(msg.twist.linear.x, msg.twist.angular.z, Duration.from_msg(msg.duration))],
            msg.header)

    def velocity_command_array_callback(self, msg: VelocityCommandArray):
        if not self.is_active:
            return
        self._set_commands(
            [(c.twist.linear.x, c.twist.angular.z, Duration.from_msg(c.duration))
             for c in msg.objects],
            msg.header)

    def timer_callback(self):
        with self.lock:
            if not self.is_active or not self.command_received:
                return

            now = self.get_clock().now()
            v, w, duration = self.commands[self.index]

            if now > self.command_start + duration:
                if self.index < len(self.commands) - 1:
                    self.index += 1
                    self.command_start = now
                    v, w, _ = self.commands[self.index]
                else:
                    self.command_received = False
                    v, w = 0.0, 0.0

            self.publish_duty_cycles(v, w)

    # ------------------------------------------------------------------ output

    def publish_duty_cycles(self, v, w):
        scale = self.duty_scale * self.wheel_radius
        msg = DutyCycles()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.duty_cycle_left = clamp((v - w * self.base_width / 2.0) / scale)
        msg.duty_cycle_right = clamp((v + w * self.base_width / 2.0) / scale)
        self.pub.publish(msg)

    # ------------------------------------------------------------------ services

    def activate_callback(self, request, response):
        if self.is_active:
            self.get_logger().warn('Wheel controller is already active')
            response.result = False
            return response
        self.get_logger().info('Activating wheel controller')
        self.is_active = True
        response.result = True
        return response

    def cancel_callback(self, request, response):
        self.get_logger().info('Cancelling wheel controller')
        with self.lock:
            self.is_active = False
            self.command_received = False
            self.publish_duty_cycles(0.0, 0.0)
        response.result = True
        return response


def main():
    # Handle Ctrl-C ourselves: rclpy's default handler shuts the context down
    # first, which would make it impossible to send the final stop command.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = WheelController()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        # ros2 launch forwards SIGINT on top of the terminal's own Ctrl-C:
        # ignore repeats so the cleanup below is not interrupted.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Stop the timer first so the stop below is the last command sent.
        executor.shutdown(timeout_sec=1.0)
        # Make sure the motors stop when the node is killed.
        node.publish_duty_cycles(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
