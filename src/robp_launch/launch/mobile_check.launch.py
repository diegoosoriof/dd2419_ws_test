import os
import shutil
import subprocess
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource, FrontendLaunchDescriptionSource

def _stop_teleop(context):
    subprocess.run(['pkill', '-INT', '-f', 'teleop_velocity_cmd .*__node:=teleop'])


def generate_launch_description():

    # 2. Phidgets (motors and IMU)
    launch_phidgets = IncludeLaunchDescription(
        FrontendLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('robp_launch'),
                'launch',
                'phidgets_launch.yaml'
            ])
        )
    )

    # 3. Lidar (RPLidar)
    launch_lidar = IncludeLaunchDescription(
        FrontendLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('robp_launch'),
                'launch',
                'lidar_launch.yaml'
            ])
        )
    )

    # 4. Odometry V2
    odom_params = PathJoinSubstitution([
        FindPackageShare('odometry'),
        'config',
        'odometry.yaml'
    ])
    
    odom_node = Node(
        package='odometry',
        executable='odometry',
        name='odometry',
        output='screen',
        parameters=[odom_params],
    )

    launch_static_transforms = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('robp_launch'),
                'launch',
                'static_transforms.launch.py'
            ])
        )
    ) 

    # 5. Wheel controller: velocity commands -> motor duty cycles
    wheel_controller_node = Node(
        package='sanity_check',
        executable='wheel_controller',
        name='wheel_controller',
        output='screen',
    )

    # 6. Keyboard teleop (publishes /velocity_command).
    # It reads raw keys from stdin, which ros2 launch does not provide, so it
    # runs in its own terminal window. Disable with teleop:=false when there
    # is no display (e.g. over SSH) and run it by hand instead:
    #   pixi run ros2 run sanity_check teleop_velocity_cmd
    teleop_arg = DeclareLaunchArgument(
        'teleop',
        default_value='true',
        description='Open the keyboard teleop in a new gnome-terminal window',
    )

    teleop_node = Node(
        package='sanity_check',
        executable='teleop_velocity_cmd',
        name='teleop',
        # Ubuntu's /usr/bin/gnome-terminal is a Python wrapper that prints a
        # traceback on Ctrl-C; call the real binary when it exists.
        prefix=(shutil.which('gnome-terminal.real') or 'gnome-terminal') + ' --wait --',
        condition=IfCondition(LaunchConfiguration('teleop')),
    )

    # The teleop runs under gnome-terminal-server, not under ros2 launch, so
    # it does not get the launch's Ctrl-C. Stop it explicitly on shutdown
    # (matches only the instance started here, via its launch-set node name).
    stop_teleop = RegisterEventHandler(
        OnShutdown(on_shutdown=[OpaqueFunction(function=_stop_teleop)]),
        condition=IfCondition(LaunchConfiguration('teleop')),
    )

    return LaunchDescription([
        teleop_arg,
        launch_phidgets,
        # launch_lidar,
        odom_node,
        launch_static_transforms,
        wheel_controller_node,
        teleop_node,
        stop_teleop,
    ])