#!/usr/bin/env python3
"""
CARLA Game Driver — Simple Road-Center Follower
================================================
Dead-simple controller: go straight, correct only on large deviations.

Logic:
  1. YOLO segments the road → binary mask
  2. Find road center at a few scan rows
  3. Compare road center to image center → offset in pixels
  4. If offset < deadband → steer 0 (go straight)
  5. If offset > deadband → steer proportionally via motor bursts
  6. Constant speed ~5 km/h

No path projection, no pure pursuit, no bicycle model.
Just: "am I in the middle? yes → straight, no → correct."
"""

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Header
from carla_msgs.msg import CarlaEgoVehicleControl
from cv_bridge import CvBridge

import cv2
import numpy as np
import math
import time
import os

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# ── Constants ────────────────────────────────────────────────────────
MAX_STEER_DEG = 20.0
BURST_MS = 100           # motor burst interval
ANGLE_PER_BURST = 1.0   # degrees per burst
OUTER_PX = 100          # beyond this → correct path (steer opposite)
INNER_PX = 50           # between inner and outer → unwind wheel toward 0
                        # within inner → hold wheel
STEER_GAIN = 0.15       # degrees of steer per pixel of offset (outer zone)
TARGET_SPEED_KMH = 5.0
THROTTLE = 0.4


# ── Simple Road-Center Finder ───────────────────────────────────────

def find_road_center(mask, scan_rows=5):
    """Find road center offset from image center.

    Scans a few rows in the lower half of the image, finds the
    midpoint of road pixels, and returns (offset_px, center_x, img_cx).

    offset_px > 0 → road center is to the RIGHT of the car
    offset_px < 0 → road center is to the LEFT of the car
    Returns (None, None, None) if no road found.
    """
    h, w = mask.shape[:2]
    img_cx = w / 2.0

    # Scan rows in the lower-middle portion (where road is most visible)
    # 50%–75% of image height
    row_positions = np.linspace(int(h * 0.75), int(h * 0.50), scan_rows, dtype=int)

    centers = []
    for row_y in row_positions:
        if row_y < 0 or row_y >= h:
            continue
        road_px = np.where(mask[row_y, :] > 127)[0]
        if len(road_px) < 10:
            continue
        mid = (road_px[0] + road_px[-1]) / 2.0
        centers.append(mid)

    if not centers:
        return None, None, None

    road_cx = float(np.mean(centers))
    offset = road_cx - img_cx  # positive = road center is right of car
    return offset, road_cx, img_cx


# ── Motor Burst Steering ────────────────────────────────────────────

class MotorSteering:
    """Motor burst steering.

    Motor 50 = STOP = freeze wheel exactly where it is.
    Motor 51 = turn right by 1° per burst.
    Motor 49 = turn left by 1° per burst.
    """

    def __init__(self):
        self.angle = 0.0        # current wheel angle (degrees)
        self.motor = 50         # 49=left, 50=stop, 51=right
        self._last_burst = 0.0

    def hold(self):
        """Stop the motor — wheel stays at its current angle."""
        self.motor = 50
        # angle stays exactly where it is — no change
        return self.angle

    def update(self, desired_deg):
        """Step toward desired angle by one burst if interval elapsed."""
        desired_deg = max(-MAX_STEER_DEG, min(MAX_STEER_DEG, desired_deg))
        error = desired_deg - self.angle

        now = time.time() * 1000.0
        if now - self._last_burst < BURST_MS:
            return self.angle
        self._last_burst = now

        if abs(error) < 1.0:
            self.motor = 50  # close enough, hold
            return self.angle

        if error > 0:
            self.motor = 51
            self.angle = min(MAX_STEER_DEG, self.angle + ANGLE_PER_BURST)
        else:
            self.motor = 49
            self.angle = max(-MAX_STEER_DEG, self.angle - ANGLE_PER_BURST)

        return self.angle


# ── Main Node ────────────────────────────────────────────────────────

class CarlaGameDriver(Node):
    def __init__(self):
        super().__init__('carla_game_driver')
        self.bridge = CvBridge()

        # YOLO model
        model_path = os.path.expanduser(
            os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt')))
        if YOLO and os.path.exists(model_path):
            self.model = YOLO(model_path)
            self.get_logger().info('YOLO loaded.')
        else:
            self.model = None
            self.get_logger().error('YOLO not available!')

        self.motor = MotorSteering()
        self.speed_kmh = TARGET_SPEED_KMH

        # Subs / pubs
        self.create_subscription(
            Image, '/carla/hero/rgb/image',
            self._on_image, qos_profile_sensor_data)
        self.create_subscription(
            Float32, '/carla/hero/current_steer_angle',
            lambda m: setattr(self, '_actual_steer', m.data), 10)
        self._actual_steer = 0.0

        self.ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl,
            '/carla/hero/vehicle_control_cmd', 10)

        self.get_logger().info('Game driver ready. Waiting for images...')

    # ── Image callback ───────────────────────────────────────────────

    def _on_image(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            h, w = img.shape[:2]

            # 1. Get road mask
            mask = self._segment(img)
            if mask is None:
                self._send_control(self.motor.hold())  # keep wheel where it is
                return

            # 2. Find offset from road center
            offset, road_cx, img_cx = find_road_center(mask)

            if offset is None:
                # No road visible → hold wheel, keep rolling
                self._send_control(self.motor.hold())
                self._draw(img, mask, None, None, None)
                return

            # 3. Decide steering — 3-zone hysteresis
            if abs(offset) > OUTER_PX:
                # OUTER zone: correct path (steer opposite to drift)
                desired = STEER_GAIN * offset
                desired = max(-MAX_STEER_DEG, min(MAX_STEER_DEG, desired))
                actual = self.motor.update(desired)
                zone = 'CORRECT'
            elif abs(offset) > INNER_PX:
                # INNER zone: unwind wheels back toward 0° (straighten)
                actual = self.motor.update(0.0)
                zone = 'UNWIND'
            else:
                # CENTER band: hold wheel exactly where it is
                actual = self.motor.hold()
                zone = 'CENTER'

            # 5. Send control
            self._send_control(actual)

            # 6. Visualize
            self._draw(img, mask, offset, road_cx, img_cx, zone)

        except Exception as e:
            self.get_logger().error(f'Error: {e}')

    # ── Helpers ───────────────────────────────────────────────────────

    def _segment(self, img):
        if self.model is None:
            return None
        results = self.model.predict(img, conf=0.85, verbose=False)[0]
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if results.masks is not None:
            for m in results.masks.data:
                m_np = m.cpu().numpy().astype(np.uint8)
                m_np = cv2.resize(m_np, (w, h),
                                  interpolation=cv2.INTER_NEAREST)
                mask = cv2.bitwise_or(mask, m_np * 255)
            return mask
        return None

    def _send_control(self, steer_deg):
        msg = CarlaEgoVehicleControl()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.steer = float(np.clip(steer_deg / 70.0, -1.0, 1.0))
        msg.throttle = THROTTLE
        msg.brake = 0.0
        msg.hand_brake = False
        msg.reverse = False
        msg.gear = 1
        msg.manual_gear_shift = False
        self.ctrl_pub.publish(msg)

    # ── Visualization ─────────────────────────────────────────────────

    def _draw(self, img, mask, offset, road_cx, img_cx, zone='CENTER'):
        vis = img.copy()
        h, w = vis.shape[:2]

        # Road mask overlay (green, semi-transparent)
        overlay = np.zeros_like(vis)
        overlay[mask > 127] = (0, 180, 60)
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.35, 0)

        icx = int(w / 2)
        top = int(h * 0.4)
        bot = int(h * 0.88)

        # Inner threshold lines (yellow)
        cv2.line(vis, (icx - INNER_PX, top), (icx - INNER_PX, bot),
                 (0, 200, 200), 1)
        cv2.line(vis, (icx + INNER_PX, top), (icx + INNER_PX, bot),
                 (0, 200, 200), 1)
        # Outer threshold lines (red)
        cv2.line(vis, (icx - OUTER_PX, top), (icx - OUTER_PX, bot),
                 (0, 0, 255), 1)
        cv2.line(vis, (icx + OUTER_PX, top), (icx + OUTER_PX, bot),
                 (0, 0, 255), 1)
        # Image center line (white)
        cv2.line(vis, (icx, top), (icx, bot), (255, 255, 255), 1)

        # Road center line (green)
        if road_cx is not None:
            rcx = int(road_cx)
            cv2.line(vis, (rcx, top), (rcx, bot), (0, 255, 0), 2)

        # HUD
        font = cv2.FONT_HERSHEY_SIMPLEX
        motor_names = {49: 'LEFT', 50: 'STOP', 51: 'RIGHT'}
        zone_colors = {'CORRECT': (0, 0, 255), 'UNWIND': (0, 200, 200),
                       'CENTER': (0, 255, 0)}
        y = 25
        cv2.putText(vis, f'Offset: {offset:+.0f} px' if offset else 'No road',
                    (10, y), font, 0.55, (255, 255, 255), 1)
        y += 25
        cv2.putText(vis, f'Steer: {self.motor.angle:+.1f} deg',
                    (10, y), font, 0.55, (0, 255, 255), 1)
        y += 25
        cv2.putText(vis, f'Motor: {self.motor.motor} '
                         f'({motor_names.get(self.motor.motor, "?")})',
                    (10, y), font, 0.55, (255, 200, 0), 1)
        y += 25
        cv2.putText(vis, f'Zone: {zone}',
                    (10, y), font, 0.55,
                    zone_colors.get(zone, (255, 255, 255)), 1)

        # Offset bar at bottom
        bar_y = h - 30
        bar_h = 20
        cv2.rectangle(vis, (0, bar_y), (w, bar_y + bar_h), (40, 40, 40), -1)
        # Center marker
        cv2.line(vis, (icx, bar_y), (icx, bar_y + bar_h),
                 (255, 255, 255), 2)
        # Inner zone (dark green fill)
        cv2.rectangle(vis, (icx - INNER_PX, bar_y),
                      (icx + INNER_PX, bar_y + bar_h),
                      (0, 80, 0), -1)
        # Outer zone boundaries
        cv2.line(vis, (icx - OUTER_PX, bar_y),
                 (icx - OUTER_PX, bar_y + bar_h), (0, 0, 255), 2)
        cv2.line(vis, (icx + OUTER_PX, bar_y),
                 (icx + OUTER_PX, bar_y + bar_h), (0, 0, 255), 2)
        # Inner boundaries on bar
        cv2.line(vis, (icx - INNER_PX, bar_y),
                 (icx - INNER_PX, bar_y + bar_h), (0, 200, 200), 1)
        cv2.line(vis, (icx + INNER_PX, bar_y),
                 (icx + INNER_PX, bar_y + bar_h), (0, 200, 200), 1)
        # Offset indicator
        if offset is not None:
            ox = int(icx + offset)
            ox = max(5, min(w - 5, ox))
            dot_color = zone_colors.get(zone, (255, 255, 255))
            cv2.circle(vis, (ox, bar_y + bar_h // 2), 8, dot_color, -1)

        cv2.imshow('Game Driver', vis)
        cv2.waitKey(1)


# ── Entry point ──────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = CarlaGameDriver()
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
