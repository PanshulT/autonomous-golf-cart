#!/usr/bin/env python3
"""
CARLA Heading Driver
====================
Road-center follower that displays the car's actual heading (from IMU,
which is co-located with the LiDAR) AND the estimated road direction (derived
from the YOLO road mask).

Heading HUD strip is drawn at the TOP of the game window:
  ┌──────────────────────────────────────────────────────────────────────┐
  │  Car: 045.3° NE  │  Road: 042.1°  │  ΔHdg: +3.2°  │  IMU: OK      │
  └──────────────────────────────────────────────────────────────────────┘
A mini compass in the top-right corner shows both arrows overlaid:
  - White arrow  = car heading (from IMU)
  - Green arrow  = road direction (from mask)

Steering logic is the same 3-zone hysteresis as carla_game_driver.py.
No serial output — CARLA control only.

IMU topic:  /carla/hero/imu    (requires carla_heading_spawn.py --ros2)
Image topic: /carla/hero/rgb/image
"""

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import Image, Imu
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

# ─── Steering constants (same as carla_game_driver) ──────────────────────────
MAX_STEER_DEG  = 20.0
BURST_MS       = 100
ANGLE_PER_BURST = 1.0
OUTER_PX       = 100   # red zone boundary
INNER_PX       = 50    # yellow zone boundary
STEER_GAIN     = 0.15
TARGET_SPEED_KMH = 5.0
THROTTLE       = 0.4

# ─── Compass display ──────────────────────────────────────────────────────────
COMPASS_R      = 55    # radius of the mini compass circle (px)
COMPASS_MARGIN = 10    # margin from top-right corner

# ─── Heading HUD strip ────────────────────────────────────────────────────────
HUD_H          = 50    # height of the heading strip at the top


# =============================================================================
# Heading helpers
# =============================================================================

def quat_to_yaw_deg(q):
    """
    Convert geometry_msgs/Quaternion to yaw angle in degrees.
    Returns yaw in [0, 360).
    Note: CARLA IMU uses ROS convention (ENU frame).
    """
    # q.x, q.y, q.z, q.w
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw_rad = math.atan2(siny_cosp, cosy_cosp)
    yaw_deg = math.degrees(yaw_rad)
    return yaw_deg % 360.0


def deg_to_compass(deg):
    """Convert 0–360° to compass label (N, NE, E, SE, S, SW, W, NW)."""
    dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    idx  = int((deg + 22.5) / 45.0) % 8
    return dirs[idx]


def estimate_road_heading(mask, scan_rows=10):
    """
    Estimate the road direction angle from the YOLO mask.

    Strategy:
      1. Sample road centre-x at multiple rows across the lower half.
      2. Fit a line through (row_y, center_x) pairs using np.polyfit.
      3. The slope gives dx/dy in image space → heading angle.

    Returns:
      road_angle_deg: angle measured clockwise from straight-ahead (0° = straight).
                      Positive = road bends/points to the right.
      None if not enough road pixels.
    """
    h, w = mask.shape[:2]
    row_positions = np.linspace(int(h * 0.85), int(h * 0.35), scan_rows, dtype=int)

    ys, xs = [], []
    for row_y in row_positions:
        if row_y < 0 or row_y >= h:
            continue
        road_px = np.where(mask[row_y, :] > 127)[0]
        if len(road_px) < 10:
            continue
        cx = (road_px[0] + road_px[-1]) / 2.0
        ys.append(row_y)
        xs.append(cx)

    if len(xs) < 3:
        return None

    # polyfit: x = m*y + b  (we predict x from y because y always increases)
    coeffs = np.polyfit(ys, xs, 1)
    slope = coeffs[0]   # dx/dy in image space

    # Convert slope to angle: 0° = straight ahead (slope=0), + = road veers right
    # Note: image y increases downwards. If road veers right (looking forward), dx/dy is negative.
    road_angle_deg = math.degrees(math.atan(-slope))
    return road_angle_deg


# =============================================================================
# Road-center finder (same as carla_game_driver)
# =============================================================================

def find_road_center(mask, scan_rows=5):
    h, w = mask.shape[:2]
    img_cx = w / 2.0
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
    offset = road_cx - img_cx
    return offset, road_cx, img_cx


# =============================================================================
# Motor burst steering (same as carla_game_driver)
# =============================================================================

class MotorSteering:
    def __init__(self):
        self.angle = 0.0
        self.motor = 50
        self._last_burst = 0.0

    def hold(self):
        self.motor = 50
        return self.angle

    def update(self, desired_deg):
        desired_deg = max(-MAX_STEER_DEG, min(MAX_STEER_DEG, desired_deg))
        error = desired_deg - self.angle

        now = time.time() * 1000.0
        if now - self._last_burst < BURST_MS:
            return self.angle
        self._last_burst = now

        if abs(error) < 1.0:
            self.motor = 50
            return self.angle

        if error > 0:
            self.motor = 51
            self.angle = min(MAX_STEER_DEG, self.angle + ANGLE_PER_BURST)
        else:
            self.motor = 49
            self.angle = max(-MAX_STEER_DEG, self.angle - ANGLE_PER_BURST)

        return self.angle


# =============================================================================
# Main Node
# =============================================================================

class CarlaHeadingDriver(Node):
    def __init__(self):
        super().__init__('carla_heading_driver')
        self.bridge = CvBridge()

        # ── YOLO ──────────────────────────────────────────────────────────
        model_path = os.path.expanduser(
            os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt')))
        if YOLO and os.path.exists(model_path):
            self.model = YOLO(model_path)
            self.get_logger().info('YOLO loaded.')
        else:
            self.model = None
            self.get_logger().error('YOLO model not found — heading still works.')

        self.motor = MotorSteering()

        # ── Heading state ─────────────────────────────────────────────────
        self._car_heading_deg  = None   # from IMU (None = not received yet)
        self._road_heading_deg = None   # from mask fit
        self._imu_ok           = False
        self._actual_steer     = 0.0

        # ── Subscribers ───────────────────────────────────────────────────
        # Camera image
        self.create_subscription(
            Image, '/carla/hero/rgb/image',
            self._on_image, qos_profile_sensor_data)

        # IMU (from LiDAR unit) — use best-effort so we don't miss any data
        imu_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE)
        self.create_subscription(
            Imu, '/carla/hero/imu',
            self._on_imu, imu_qos)

        # Current steer echo from spawner
        self.create_subscription(
            Float32, '/carla/hero/current_steer_angle',
            lambda m: setattr(self, '_actual_steer', m.data), 10)

        # ── Publishers ────────────────────────────────────────────────────
        self.ctrl_pub = self.create_publisher(
            CarlaEgoVehicleControl,
            '/carla/hero/vehicle_control_cmd', 10)

        self.get_logger().info(
            'Heading driver ready.  Waiting for IMU + images...')

    # ── IMU callback ───────────────────────────────────────────────────────

    def _on_imu(self, msg):
        """Extract yaw (heading) from IMU quaternion."""
        try:
            self._car_heading_deg = quat_to_yaw_deg(msg.orientation)
            self._imu_ok = True
        except Exception as e:
            self.get_logger().error(f'IMU parse error: {e}')
            self._imu_ok = False

    # ── Image callback ────────────────────────────────────────────────────

    def _on_image(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            # 1. Segment road
            mask = self._segment(img)
            if mask is None:
                self._send_control(self.motor.hold())
                return

            # 2. Estimate road heading from mask
            self._road_heading_deg = estimate_road_heading(mask)

            # 3. Find lateral offset (for steering)
            offset, road_cx, img_cx = find_road_center(mask)

            if offset is None:
                self._send_control(self.motor.hold())
                self._draw(img, mask, None, None, None, 'CENTER')
                return

            # 4. 3-zone steering (same as carla_game_driver)
            if abs(offset) > OUTER_PX:
                desired = STEER_GAIN * offset
                desired = max(-MAX_STEER_DEG, min(MAX_STEER_DEG, desired))
                actual = self.motor.update(desired)
                zone = 'CORRECT'
            elif abs(offset) > INNER_PX:
                actual = self.motor.update(0.0)
                zone = 'UNWIND'
            else:
                actual = self.motor.hold()
                zone = 'CENTER'

            # 5. Send control
            self._send_control(actual)

            # 6. Visualize with heading HUD
            self._draw(img, mask, offset, road_cx, img_cx, zone)

        except Exception as e:
            self.get_logger().error(f'Image error: {e}')

    # ── Helpers ───────────────────────────────────────────────────────────

    def _segment(self, img):
        if self.model is None:
            return None
        results = self.model.predict(img, conf=0.85, verbose=False)[0]
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if results.masks is not None:
            for m in results.masks.data:
                m_np = m.cpu().numpy().astype(np.uint8)
                m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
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

    # ── Visualization ─────────────────────────────────────────────────────

    def _draw(self, img, mask, offset, road_cx, img_cx, zone='CENTER'):
        vis = img.copy()
        h, w = vis.shape[:2]

        # ── Road mask overlay ─────────────────────────────────────────────
        overlay = np.zeros_like(vis)
        overlay[mask > 127] = (0, 180, 60)
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.35, 0)

        icx = int(w / 2)
        top = int(h * 0.4)
        bot = int(h * 0.88)

        # Lane threshold lines
        cv2.line(vis, (icx - INNER_PX, top), (icx - INNER_PX, bot), (0, 200, 200), 1)
        cv2.line(vis, (icx + INNER_PX, top), (icx + INNER_PX, bot), (0, 200, 200), 1)
        cv2.line(vis, (icx - OUTER_PX, top), (icx - OUTER_PX, bot), (0, 0, 255), 1)
        cv2.line(vis, (icx + OUTER_PX, top), (icx + OUTER_PX, bot), (0, 0, 255), 1)
        cv2.line(vis, (icx, top), (icx, bot), (255, 255, 255), 1)

        if road_cx is not None:
            cv2.line(vis, (int(road_cx), top), (int(road_cx), bot), (0, 255, 0), 2)

        # ── Standard HUD (left side, below the heading strip) ────────────
        font = cv2.FONT_HERSHEY_SIMPLEX
        motor_names = {49: 'LEFT', 50: 'STOP', 51: 'RIGHT'}
        zone_colors = {
            'CORRECT': (0, 0, 255),
            'UNWIND':  (0, 200, 200),
            'CENTER':  (0, 255, 0)
        }
        y_hud = HUD_H + 30
        cv2.putText(vis, f'Offset: {offset:+.0f} px' if offset is not None else 'No road',
                    (10, y_hud), font, 0.55, (255, 255, 255), 1)
        y_hud += 25
        cv2.putText(vis, f'Steer: {self.motor.angle:+.1f} deg',
                    (10, y_hud), font, 0.55, (0, 255, 255), 1)
        y_hud += 25
        cv2.putText(vis, f'Motor: {self.motor.motor} '
                         f'({motor_names.get(self.motor.motor, "?")})',
                    (10, y_hud), font, 0.55, (255, 200, 0), 1)
        y_hud += 25
        cv2.putText(vis, f'Zone: {zone}',
                    (10, y_hud), font, 0.55,
                    zone_colors.get(zone, (255, 255, 255)), 1)

        # ── Heading HUD strip (TOP) ───────────────────────────────────────
        self._draw_heading_strip(vis, w)

        # ── Mini compass (top-right) ──────────────────────────────────────
        self._draw_compass(vis, w)

        # ── Offset bar (bottom) ───────────────────────────────────────────
        bar_y = h - 30
        bar_h = 20
        cv2.rectangle(vis, (0, bar_y), (w, bar_y + bar_h), (40, 40, 40), -1)
        cv2.line(vis, (icx, bar_y), (icx, bar_y + bar_h), (255, 255, 255), 2)
        cv2.rectangle(vis, (icx - INNER_PX, bar_y), (icx + INNER_PX, bar_y + bar_h), (0, 80, 0), -1)
        cv2.line(vis, (icx - OUTER_PX, bar_y), (icx - OUTER_PX, bar_y + bar_h), (0, 0, 255), 2)
        cv2.line(vis, (icx + OUTER_PX, bar_y), (icx + OUTER_PX, bar_y + bar_h), (0, 0, 255), 2)
        cv2.line(vis, (icx - INNER_PX, bar_y), (icx - INNER_PX, bar_y + bar_h), (0, 200, 200), 1)
        cv2.line(vis, (icx + INNER_PX, bar_y), (icx + INNER_PX, bar_y + bar_h), (0, 200, 200), 1)
        if offset is not None:
            ox = int(icx + offset)
            ox = max(5, min(w - 5, ox))
            cv2.circle(vis, (ox, bar_y + bar_h // 2), 8,
                       zone_colors.get(zone, (255, 255, 255)), -1)

        cv2.imshow('Heading Driver', vis)
        cv2.waitKey(1)

    def _draw_heading_strip(self, vis, w):
        """
        Draw a semi-transparent heading info strip across the top of the frame.
        Content:
          Car Heading  |  Road Dir  |  ΔHeading  |  IMU status
        """
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Dark semi-transparent background for the strip
        strip = vis[0:HUD_H, 0:w].copy()
        cv2.rectangle(strip, (0, 0), (w, HUD_H), (20, 20, 20), -1)
        vis[0:HUD_H, 0:w] = cv2.addWeighted(
            vis[0:HUD_H, 0:w], 0.3, strip, 0.7, 0)

        # Separator lines
        for x_sep in [w // 3, 2 * w // 3]:
            cv2.line(vis, (x_sep, 5), (x_sep, HUD_H - 5), (80, 80, 80), 1)

        # ── Car Heading (column 1) ─────────────────────────────────────
        if self._car_heading_deg is not None:
            # First time we see heading, set it as reference (0 point)
            if not hasattr(self, '_initial_heading'):
                self._initial_heading = self._car_heading_deg
            
            # Calculate relative heading
            rel_heading = self._car_heading_deg - self._initial_heading
            
            # Normalize to [-180, 180]
            if rel_heading > 180:
                rel_heading -= 360
            elif rel_heading < -180:
                rel_heading += 360
                
            car_str = f'Car: {rel_heading:+.1f} deg'
            car_color = (255, 255, 255)
        else:
            car_str = 'Car: --- (no IMU)'
            car_color = (100, 100, 100)

        cv2.putText(vis, car_str, (10, 32), font, 0.58, car_color, 1,
                    cv2.LINE_AA)

        # ── Road Direction (column 2) ──────────────────────────────────
        col2_x = w // 3 + 15
        if self._road_heading_deg is not None:
            road_str = f'Road: {self._road_heading_deg:+.1f} deg'
            road_color = (0, 255, 120)
        else:
            road_str = 'Road: ---'
            road_color = (100, 100, 100)

        cv2.putText(vis, road_str, (col2_x, 32), font, 0.58, road_color, 1,
                    cv2.LINE_AA)

        # ── IMU Status (column 3) ──────────────────────────────────────
        col3_x = 2 * w // 3 + 15
        if self._imu_ok:
            imu_str   = 'IMU: OK'
            imu_color = (0, 220, 0)
        else:
            imu_str   = 'IMU: NO'
            imu_color = (0, 0, 220)

        cv2.putText(vis, imu_str, (col3_x, 32), font, 0.58, imu_color, 1,
                    cv2.LINE_AA)

    def _draw_compass(self, vis, w):
        """
        Draw a mini compass in the top-right corner.
          White filled arrow  = car heading (from IMU)
          Green filled arrow  = road direction (from mask)
        Compass north = top of the image = straight-ahead direction.
        """
        # Centre of compass circle — top-right area, below the heading strip
        cx = w - COMPASS_R - COMPASS_MARGIN - 5
        cy = HUD_H + COMPASS_R + COMPASS_MARGIN

        # Background circle
        cv2.circle(vis, (cx, cy), COMPASS_R + 2, (30, 30, 30), -1)
        cv2.circle(vis, (cx, cy), COMPASS_R, (60, 60, 60), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX

        def draw_arrow(angle_deg, color, thickness=2, tip_len=0.35):
            """Draw an arrow from centre pointing at angle_deg (0=N, CW+)."""
            rad = math.radians(angle_deg - 90)  # -90 rotates so 0° = up
            tip_x = int(cx + (COMPASS_R - 8) * math.cos(rad))
            tip_y = int(cy + (COMPASS_R - 8) * math.sin(rad))
            tail_x = int(cx - (COMPASS_R // 3) * math.cos(rad))
            tail_y = int(cy - (COMPASS_R // 3) * math.sin(rad))
            cv2.arrowedLine(vis, (tail_x, tail_y), (tip_x, tip_y),
                            color, thickness, tipLength=tip_len,
                            line_type=cv2.LINE_AA)

        # Road heading arrow (green) — relative to car (straight ahead = 0°)
        if self._road_heading_deg is not None:
            draw_arrow(self._road_heading_deg, (0, 220, 80), thickness=2)

        # Car heading arrow (white) — north reference is straight ahead
        draw_arrow(0.0, (200, 200, 200), thickness=3)  # north reference

        # Centre dot
        cv2.circle(vis, (cx, cy), 4, (255, 255, 0), -1)

        # Legend
        leg_y = cy + COMPASS_R + 15
        cv2.putText(vis, 'Car', (cx - COMPASS_R, leg_y), font, 0.38, (200, 200, 200), 1)
        cv2.putText(vis, 'Road', (cx + 5, leg_y), font, 0.38, (0, 220, 80), 1)


# =============================================================================
# Entry point
# =============================================================================

def main(args=None):
    rclpy.init(args=args)
    node = CarlaHeadingDriver()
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
