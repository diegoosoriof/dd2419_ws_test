
import os
import csv
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

def generate_launch_description():

    # map -> odom static transform
    # TODO eventually it should be broadcasted by the node that reads the workspace
    baselink_to_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='odom_to_baselink',
        arguments=[
            '--x', '0',
            '--y', '0',
            '--z', '0',
            '--qx', '0',
            '--qy', '0',
            '--qz', '0',
            '--qw', '1',
            '--frame-id', 'odom',
            '--child-frame-id', 'base_link'
        ],
        output='screen'
    )
    # --- Read the starting position from map.csv ---
    map_file = 'workspaces/workspace_1/map.csv'
    start_x, start_y, start_yaw = 0.0, 0.0, 0.0

    if os.path.exists(map_file):
        # Using utf-8-sig to prevent the invisible BOM character bug we hit earlier
        with open(map_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'Type' in row and row['Type'].strip() == 'S':
                    start_x = float(row['x']) * 0.01
                    start_y = float(row['y']) * 0.01
                    start_yaw = float(row['angle'])
                    break
    # -----------------------------------------------
    
    # map -> odom static transform
    odom_to_map_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='map_to_odom_tf',
        arguments=[
            '--x', str(start_x),
            '--y', str(start_y),
            '--z', '0.04921',
            '--yaw', str(start_yaw),
            '--pitch', '0',
            '--roll', '0',
            '--frame-id', 'map',
            '--child-frame-id', 'odom'
        ],
        output='screen'
    )

    # base_link -> realsense_camera_link static transform
    camera_to_base_link_tf = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='base_to_camera_tf',
            arguments=[
                '--x', '0.08',
                '--y', '0',
                '--z', '0.055',
                # '--qx', '-0.5',
                # '--qy', '0.5',
                # '--qz', '-0.5',
                # '--qw', '0.5',
                '--frame-id', 'base_link',
                '--child-frame-id', 'realsense_camera_link'
            ],
            output='screen'
        )

    # base_link -> lidar static transform
    lidar_to_base_link_tf = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='base_to_lidar_tf',
            arguments=[
                '--x', '0.008',
                '--y', '0.105',
                '--z', '0.085',
                '--frame-id', 'base_link',
                '--child-frame-id', 'lidar_link'
            ],
            output='screen'
        )
    

    # base_link -> arm base static transform
    # TODO check parameters with real measurements, they are currently estimated
    arm_base_to_base_link_tf = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='arm_base_to_base_link_tf',
            arguments=[
                '--x', '0.008',
                '--y', '-0.09',
                '--z', '0.145',
                '--frame-id', 'base_link',
                '--child-frame-id', 'arm_base'
            ],
            output='screen'
        )

    return LaunchDescription([
        odom_to_map_tf,
        camera_to_base_link_tf,
        lidar_to_base_link_tf,
        arm_base_to_base_link_tf,
        baselink_to_odom,
    ])