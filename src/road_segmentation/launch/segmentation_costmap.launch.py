"""Road segmentation -> semantic costmap (OccupancyGrid for Nav2)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    camera_topic = LaunchConfiguration('camera_topic')
    return LaunchDescription([
        DeclareLaunchArgument('camera_topic', default_value='/camera/camera/color/image_raw',
                              description='RGB image topic (RealSense or CARLA)'),
        Node(package='road_segmentation', executable='road_segmentation_node.py',
             name='road_segmentation_node', output='screen',
             parameters=[{'camera_topic': camera_topic, 'show_display': False}]),
        Node(package='road_segmentation', executable='mask_to_costmap_node.py',
             name='mask_to_costmap_node', output='screen'),
    ])
