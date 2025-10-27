import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node

def generate_launch_description():
    pkg_name = 'depth_fusion_ros'

    depth_fusion_params_file = os.path.join(
        get_package_share_directory(pkg_name),
        'config',
        'params.yaml'
    )

    # --- Global: hide everything below ERROR ---
    # (Node-specific --log-level can override this)
    global_log_gate = SetEnvironmentVariable(
        name='RCUTILS_LOGGING_SEVERITY_THRESHOLD', value='ERROR'
    )

    # 1) Fusion node: visible INFO on screen
    depth_fusion_node = Node(
        package=pkg_name,
        executable='depth_fusion_node',
        name='depth_fusion_node',
        output='screen',
        parameters=[depth_fusion_params_file],
        arguments=[
            '--ros-args', '--log-level', 'depth_fusion_node:=info'
        ],
    )

    # 2) RGB-D odom: send to file, log only errors (no screen)
    rgbd_odometry_node = Node(
        package='rtabmap_odom',
        executable='rgbd_odometry',
        name='rgbd_odometry',
        output='log',
        parameters=[{
            "frame_id": "camera_color_optical_frame",
            "odom_frame_id": "odom",
            "publish_tf": True,
            "wait_for_transform": 0.1,
            "approx_sync": True,
            "approx_sync_max_interval": 0.05,
            "topic_queue_size": 100,
            "sync_queue_size": 100,
            "subscribe_rgbd": False,
            "publish_null_when_lost": False,
            "Odom/Strategy": "1",
            "Rtabmap/LoggerLevel": "error",  # RTAB-Map internal level
        }],
        arguments=[
            '--ros-args', '--log-level', 'rgbd_odometry:=fatal'  # ROS logger
        ],
        remappings=[
            ("rgb/image", "/camera/color/image_raw"),
            ("depth/image", "/camera/aligned_depth_to_color/image_raw"),
            ("rgb/camera_info", "/camera/color/camera_info"),
        ],
        # prefix=['bash','-lc','exec >/dev/null 2>&1']
    )

    # 3) RTAB-Map SLAM: send to file, log only errors (no screen)
    rtabmap_slam_node = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        name='rtabmap',
        output='log',
        parameters=[{
            "frame_id": "camera_color_optical_frame",
            "subscribe_depth": True,
            "subscribe_rgb": True,
            "approx_sync": True,
            "publish_tf": False,
            "approx_sync_max_interval": 0.05,
            "topic_queue_size": 100,
            "sync_queue_size": 100,
            "Rtabmap/DetectionRate": "1",
            "Rtabmap/LoggerLevel": "error",
        }],
        arguments=[
            '--ros-args', '--log-level', 'rtabmap:=fatal'
        ],
        remappings=[
            ("rgb/image", "/camera/color/image_raw"),
            ("depth/image", "/fused_depth/image_raw"),
            ("rgb/camera_info", "/fused_depth/camera_info"),
        ],
        # Uncomment for total silence:
        # prefix=['bash','-lc','exec >/dev/null 2>&1']
    )

    return LaunchDescription([
        global_log_gate,
        depth_fusion_node,
        rgbd_odometry_node,
        rtabmap_slam_node,
    ])
