#!/usr/bin/env python3
"""
RealSense D435i RGB Publisher
==============================
Captures RGB frames from an Intel RealSense D435i camera
and publishes them on /bitsauto/rgb/image as sensor_msgs/Image.
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import pyrealsense2 as rs
import numpy as np


class RealSensePublisher(Node):
    def __init__(self):
        super().__init__('realsense_publisher')
        self.bridge = CvBridge()

        # Publisher
        self.pub = self.create_publisher(Image, '/bitsauto/rgb/image', 10)

        # RealSense pipeline
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

        try:
            self.pipeline.start(config)
            self.get_logger().info('RealSense D435i started. Publishing on /bitsauto/rgb/image')
        except Exception as e:
            self.get_logger().error(f'Failed to start RealSense: {e}')
            raise

        # Timer at 30 Hz
        self.timer = self.create_timer(1.0 / 30.0, self._capture)

    def _capture(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                return

            # Convert to numpy array
            color_image = np.asanyarray(color_frame.get_data())

            # Publish as ROS2 Image
            msg = self.bridge.cv2_to_imgmsg(color_image, encoding='bgr8')
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'camera_color_optical_frame'
            self.pub.publish(msg)

        except Exception as e:
            self.get_logger().error(f'Capture error: {e}')

    def destroy_node(self):
        self.pipeline.stop()
        self.get_logger().info('RealSense pipeline stopped.')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RealSensePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
