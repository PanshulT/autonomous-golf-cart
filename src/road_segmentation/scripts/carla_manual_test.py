#!/usr/bin/env python3
"""
Manual steering test — verify motor burst logic + wheel persistence.

Controls (press in the OpenCV window):
    Q  → steer LEFT continuously (motor 49) until max left (-20°)
    E  → steer RIGHT continuously (motor 51) until max right (+20°)
    X  → STOP steering motor (hold current angle)
    ESC → quit

Speed is constant 5 km/h.
"""

import rclpy
from rclpy.node import Node
from carla_msgs.msg import CarlaEgoVehicleControl
from std_msgs.msg import Header, Float32

import cv2
import numpy as np
import math
import time

# Golf cart constants
MAX_STEER_DEG = 20.0
ANGLE_PER_BURST_DEG = 1.0
BURST_INTERVAL_MS = 50
TARGET_SPEED_KMH = 5.0


class ManualSteerTest(Node):
    def __init__(self):
        super().__init__('manual_steer_test')

        # Control publisher
        self.control_pub = self.create_publisher(
            CarlaEgoVehicleControl,
            '/carla/hero/vehicle_control_cmd', 10)

        # Listen for actual steer angle from spawn bridge
        self.actual_steer_deg = 0.0
        self.steer_sub = self.create_subscription(
            Float32, '/carla/hero/current_steer_angle',
            self._steer_cb, 10)

        # Motor state
        self.current_angle = 0.0      # our commanded angle (degrees)
        self.motor_command = 50       # 49=left, 50=stop, 51=right
        self.last_burst_time = 0.0

        # Create a small status window
        self.get_logger().info(
            'Manual Steer Test started.\n'
            '  Q = steer LEFT | E = steer RIGHT | X = STOP | ESC = quit\n'
            '  Focus the OpenCV window to capture keys.')

        # Timer at ~30 Hz
        self.timer = self.create_timer(1.0 / 30.0, self._tick)

    def _steer_cb(self, msg):
        self.actual_steer_deg = msg.data

    def _tick(self):
        # --- Read keyboard from OpenCV window ---
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            self.get_logger().info('ESC pressed — shutting down.')
            rclpy.shutdown()
            return
        elif key == ord('q') or key == ord('Q'):
            self.motor_command = 49  # LEFT
        elif key == ord('e') or key == ord('E'):
            self.motor_command = 51  # RIGHT
        elif key == ord('x') or key == ord('X'):
            self.motor_command = 50  # STOP

        # --- Motor burst logic ---
        now = time.time() * 1000.0  # ms
        if now - self.last_burst_time >= BURST_INTERVAL_MS:
            self.last_burst_time = now

            if self.motor_command == 49:  # LEFT
                self.current_angle -= ANGLE_PER_BURST_DEG
                self.current_angle = max(-MAX_STEER_DEG, self.current_angle)
            elif self.motor_command == 51:  # RIGHT
                self.current_angle += ANGLE_PER_BURST_DEG
                self.current_angle = max(-MAX_STEER_DEG,
                                         min(MAX_STEER_DEG, self.current_angle))
            # motor_command == 50 → hold angle, do nothing

        # --- Publish control ---
        msg = CarlaEgoVehicleControl()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.steer = float(np.clip(self.current_angle / 70.0, -1.0, 1.0))
        msg.throttle = 0.4  # constant forward
        msg.brake = 0.0
        msg.hand_brake = False
        msg.reverse = False
        msg.gear = 1
        msg.manual_gear_shift = False
        self.control_pub.publish(msg)

        # --- Draw status window ---
        self._draw_status()

    def _draw_status(self):
        img = np.zeros((300, 500, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)

        font = cv2.FONT_HERSHEY_SIMPLEX
        motor_names = {49: 'LEFT (Q)', 50: 'STOP (X)', 51: 'RIGHT (E)'}
        motor_colors = {49: (0, 200, 255), 50: (180, 180, 180),
                        51: (255, 200, 0)}

        y = 40
        cv2.putText(img, 'MANUAL STEER TEST', (10, y),
                    font, 0.8, (255, 255, 255), 2)

        y += 50
        cv2.putText(img, f'Motor Command: {self.motor_command} '
                         f'({motor_names.get(self.motor_command, "?")})',
                    (10, y), font, 0.6,
                    motor_colors.get(self.motor_command, (255, 255, 255)), 1)

        y += 35
        cv2.putText(img, f'Commanded Angle: {self.current_angle:+.1f} deg',
                    (10, y), font, 0.6, (0, 255, 255), 1)

        y += 35
        cv2.putText(img, f'Actual Angle:    {self.actual_steer_deg:+.1f} deg',
                    (10, y), font, 0.6, (0, 255, 128), 1)

        y += 35
        cv2.putText(img, f'CARLA steer:     {self.current_angle / 70.0:+.3f}',
                    (10, y), font, 0.6, (200, 200, 200), 1)

        # Steering bar visualization
        y += 50
        bar_x = 50
        bar_w = 400
        bar_h = 30
        cv2.rectangle(img, (bar_x, y), (bar_x + bar_w, y + bar_h),
                      (80, 80, 80), -1)
        cv2.rectangle(img, (bar_x, y), (bar_x + bar_w, y + bar_h),
                      (150, 150, 150), 1)

        # Center mark
        cx = bar_x + bar_w // 2
        cv2.line(img, (cx, y), (cx, y + bar_h), (255, 255, 255), 1)

        # Angle indicator
        pct = (self.current_angle + MAX_STEER_DEG) / (2 * MAX_STEER_DEG)
        indicator_x = int(bar_x + pct * bar_w)
        cv2.circle(img, (indicator_x, y + bar_h // 2), 10,
                   (0, 255, 255), -1)

        # Labels
        cv2.putText(img, f'-{MAX_STEER_DEG:.0f}', (bar_x - 5, y + bar_h + 20),
                    font, 0.4, (150, 150, 150), 1)
        cv2.putText(img, '0', (cx - 3, y + bar_h + 20),
                    font, 0.4, (150, 150, 150), 1)
        cv2.putText(img, f'+{MAX_STEER_DEG:.0f}',
                    (bar_x + bar_w - 15, y + bar_h + 20),
                    font, 0.4, (150, 150, 150), 1)

        cv2.imshow('Manual Steer Test', img)


def main(args=None):
    rclpy.init(args=args)
    node = ManualSteerTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
