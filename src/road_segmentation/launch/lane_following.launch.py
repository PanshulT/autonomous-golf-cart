"""Vision-based lane centering: steering_controller -> drive_bridge.

  sim:=true   CARLA camera, serial disabled (commands only published on /cart/serial_cmd)
  sim:=false  RealSense camera, UART drive-by-wire enabled
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim = LaunchConfiguration('sim')
    serial_port = LaunchConfiguration('serial_port')
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='true'),
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),

        # Simulation (CARLA)
        Node(package='road_segmentation', executable='steering_controller.py',
             name='steering_controller', output='screen', condition=IfCondition(sim),
             parameters=[{'camera_topic': '/carla/hero/rgb/image'}]),
        Node(package='road_segmentation', executable='drive_bridge.py',
             name='drive_bridge', output='screen', condition=IfCondition(sim),
             parameters=[{'serial_enabled': False}]),

        # Real cart
        Node(package='road_segmentation', executable='realsense_publisher.py',
             name='realsense_publisher', output='screen', condition=UnlessCondition(sim)),
        Node(package='road_segmentation', executable='steering_controller.py',
             name='steering_controller', output='screen', condition=UnlessCondition(sim),
             parameters=[{'camera_topic': '/bitsauto/rgb/image', 'show_display': False}]),
        Node(package='road_segmentation', executable='drive_bridge.py',
             name='drive_bridge', output='screen', condition=UnlessCondition(sim),
             parameters=[{'serial_enabled': True, 'serial_port': serial_port,
                          'command_rate_hz': 20.0}]),
    ])
