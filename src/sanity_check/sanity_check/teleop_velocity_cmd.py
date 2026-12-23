#!/usr/bin/env python

import math

import numpy as np

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from interfaces.msg import VelocityCommand
from geometry_msgs.msg import Twist
import select
import signal
import sys
import tty
import termios
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from builtin_interfaces.msg import Duration

class ControlVar:

    def __init__(self, max_value=1.0, min_value=-1.0):
        self.value = 0
        self.max_value = max_value
        self.min_value = min_value

        self.desired_value = 0
        self.K = 0.5
    
    def set_desired_value(self, desired_value):
        self.desired_value = desired_value
    
    def step(self):

        error = self.value - self.desired_value

        if np.abs(error) < 0.05:
            self.value = self.desired_value
            return

        self.value -= self.K * error 

        if self.value > self.max_value:
            self.value = self.max_value 
        
        if self.value < self.min_value:
            self.value = self.min_value

    def get_value(self):
        return self.value 



class Teleop(Node):

    def __init__(self):
        super().__init__('teleop')

        callback_group_1 = MutuallyExclusiveCallbackGroup()
        callback_group_2 = MutuallyExclusiveCallbackGroup()

        self.pub = self.create_publisher(VelocityCommand, '/velocity_command', 1)

        self.timer_1 = self.create_timer(0.1, self.check_key, callback_group=callback_group_1)
        self.timer_2 = self.create_timer(0.1, self.pub_vel_command, callback_group=callback_group_2)

        self.v = ControlVar(max_value=1, min_value=-1)
        self.w = ControlVar(max_value=1.0, min_value=-1.0)

        self.pressed = False

    def check_key(self):
        key = self.get_key()
        if key is None:
            return
        self.get_logger().info(f'Pressing :) {key}')

        if key == 'w':

            self.v.set_desired_value(0.08)
            self.w.set_desired_value(0.0)

        elif key == 's':

            self.v.set_desired_value(-0.08)
            self.w.set_desired_value(0.0)
        
        elif key == 'd':

            self.v.set_desired_value(0.0)
            self.w.set_desired_value(-0.4)

        elif key == 'a':

            self.v.set_desired_value(0.0)
            self.w.set_desired_value(0.4)

        elif key == 'e':

            self.v.set_desired_value(0.4)
            self.w.set_desired_value(-1.0)
        
        elif key == 'q':

            self.v.set_desired_value(0.4)
            self.w.set_desired_value(1.0)
        

        self.pressed = True 

    def get_key(self):
        # Non-blocking: return the most recent key typed since the last call,
        # or None. Draining the buffer avoids lag from key auto-repeat.
        # (The terminal is put in cbreak mode once, in main().)
        key = None
        while select.select([sys.stdin], [], [], 0)[0]:
            key = sys.stdin.read(1)
        return key

    def seconds_to_duration(self, seconds: float) -> Duration:
        dur = Duration()
        dur.sec = int(seconds)                       # integer seconds
        dur.nanosec = int((seconds - dur.sec) * 1e9)  # remaining nanoseconds
        return dur

    def pub_vel_command(self):

        if not self.pressed:
            self.v.set_desired_value(0)
            self.w.set_desired_value(0)

        self.v.step()
        self.w.step()

        msg = VelocityCommand()
        msg.twist.linear.x = float(self.v.get_value())
        msg.twist.angular.z = float(self.w.get_value())
        msg.duration = self.seconds_to_duration(1.0)
        msg.header.stamp = self.get_clock().now().to_msg()

        # print(f'Dr: {msg.duty_cycle_right} Dl: {msg.duty_cycle_left}')

        self.pub.publish(msg)

        self.pressed = False


def main():
    # Handle Ctrl-C/SIGINT ourselves so we can restore the terminal and send
    # a final zero command before the ROS context goes away.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Teleop()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty.setcbreak(fd)  # keys arrive immediately, Ctrl-C still raises SIGINT
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # ignore repeated Ctrl-C
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        executor.shutdown(timeout_sec=1.0)
        stop = VelocityCommand()
        stop.header.stamp = node.get_clock().now().to_msg()
        node.pub.publish(stop)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()



