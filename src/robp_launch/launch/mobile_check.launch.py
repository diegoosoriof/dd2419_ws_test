import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource, FrontendLaunchDescriptionSource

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

    launch_realsense = IncludeLaunchDescription(
        FrontendLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('robp_launch'),
                'launch',
                'realsense_launch.yaml'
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

    # 5. Wheel controller: velocity commands -> motor duty cycles.
    # Drive it with the keyboard teleop from a separate terminal:
    #   pixi run ros2 run sanity_check teleop_velocity_cmd
    wheel_controller_node = Node(
        package='sanity_check',
        executable='wheel_controller',
        name='wheel_controller',
        output='screen',
    )

    return LaunchDescription([
        launch_phidgets,
        launch_lidar,
        odom_node,
        launch_static_transforms,
        wheel_controller_node,
        launch_realsense,
    ])