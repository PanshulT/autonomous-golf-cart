#!/usr/bin/env python3
"""
CARLA Heading Cascade Controller (Compare H)
============================================
Continuous road-center follower using IMU angular velocity as steering feedback.

This script demonstrates a cascade controller designed for systems where the 
actual steering wheel angle is UNKNOWN (e.g. simple motor with no encoder).

Architecture:
1. Outer Loop (Camera): Computes heading error from road & pixel offset.
2. PID Controller: Outputs a target "Duty Cycle" based on heading error & IMU damping.
3. PWM Motor Control: Interleaves ON (49/51) and OFF (50) commands to dynamically change the motor's average speed. Large error = mostly 51. Small error = 51 then 50 then 51.

Runs on CARLA simulation.
Requires `carla_heading_spawn.py --ros2`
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

# ─── PWM PID Control Constants (Variable Motor Speed) ─────────
MAX_STEER_DEG  = 15.0
PWM_PERIOD_MS  = 100.0   # Duration of one PWM cycle in ms
STEER_CMD_SPEED_DEG_S = 30.0  # Virtual simulated physical actuator speed

# Outer Loop (Path Tracking)
K_OFFSET       = 0.05  # Virtual heading error per pixel
HEADING_DEADBAND = 1.0  # Ignore heading errors under 1.0 deg to eliminate micro-hunting
YAW_RATE_DEADBAND= 0.5  # Ignore IMU turning slower than 0.5 deg/s

# PID Tuning (Output is mapped to Duty Cycle: 0.0 to 1.0)
K_P            = 0.08  # At 10 deg error, output is 0.8 (80% ON time)
K_I            = 0.01 # Integral gain
K_D            = 1.0  # Derivative gain (damps using IMU yaw rate!)
PID_DEADBAND   = 0.1  # Minimum duty cycle (10%) to trigger motor pulse

# EMA Smoothing
EMA_ALPHA      = 0.15  # Low-pass filter for noisy YOLO detections
IMU_EMA_ALPHA  = 0.3   # Low-pass filter for IMU microscopic jitter

TARGET_SPEED_KMH = 5.0
THROTTLE       = 0.4

# ─── Display Constants ──────────────────────────────────────────────────────
COMPASS_R      = 55
COMPASS_MARGIN = 10
HUD_H          = 50

# =============================================================================
# Math / Helpers
# =============================================================================

def quat_to_yaw_deg(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    yaw_rad = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(yaw_rad) % 360.0

def estimate_road_heading(mask, scan_rows=10):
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

    coeffs = np.polyfit(ys, xs, 1)
    slope = coeffs[0]
    # Note: image y increases downwards. If road veers right (looking forward), dx/dy is negative.
    return math.degrees(math.atan(-slope))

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
# Motor Simulator (Cascade Inner Loop)
# =============================================================================

class PWM_MotorSteering:
    def __init__(self):
        self.angle = 0.0  # internal state only used for CARLA command simulation
        self.motor = 50
        self._last_update = time.time()
        self._cycle_start = time.time()

    def hold(self):
        self.motor = 50
        return self.angle

    def update(self, pid_output):
        now = time.time()
        dt = now - self._last_update
        self._last_update = now

        # Start a new PWM cycle
        if (now - self._cycle_start) >= (PWM_PERIOD_MS / 1000.0):
            self._cycle_start = now
            
        time_in_cycle_s = now - self._cycle_start
        duty_cycle = min(1.0, abs(pid_output))
        on_time_s = duty_cycle * (PWM_PERIOD_MS / 1000.0)

        # PWM Logic: Interleave 51/49 with 50 based on calculated duty cycle
        if duty_cycle < PID_DEADBAND:
            self.motor = 50
        elif time_in_cycle_s < on_time_s:
            # We are in the 'ON' phase of the cycle
            self.motor = 51 if pid_output > 0 else 49
        else:
            # We are in the 'OFF' phase of the cycle
            self.motor = 50

        # Simulate Physical CARLA Actuator
        if self.motor == 51:
            self.angle = min(MAX_STEER_DEG, self.angle + STEER_CMD_SPEED_DEG_S * dt)
        elif self.motor == 49:
            self.angle = max(-MAX_STEER_DEG, self.angle - STEER_CMD_SPEED_DEG_S * dt)

        return self.angle

# =============================================================================
# Main Node
# =============================================================================

class CarlaCascadeDriver(Node):
    def __init__(self):
        super().__init__('carla_cascade_driver')
        self.bridge = CvBridge()

        model_path = os.path.expanduser(os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt')))
        if YOLO and os.path.exists(model_path):
            self.model = YOLO(model_path)
            self.get_logger().info('YOLO loaded.')
        else:
            self.model = None

        self.motor = PWM_MotorSteering()

        # States
        self._car_heading_deg  = None
        self._road_heading_deg = 0.0
        self._ema_offset       = 0.0
        self._ema_heading      = 0.0
        self._initialized_ema  = False

        self._actual_yaw_rate  = 0.0
        self._smoothed_yaw_rate = 0.0
        self._pid_output       = 0.0
        self._error_angle      = 0.0
        self._integral_error   = 0.0
        self._prev_time        = None
        self._imu_ok           = False

        self.create_subscription(Image, '/carla/hero/rgb/image', self._on_image, qos_profile_sensor_data)
        
        imu_qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)
        self.create_subscription(Imu, '/carla/hero/imu', self._on_imu, imu_qos)

        self.ctrl_pub = self.create_publisher(CarlaEgoVehicleControl, '/carla/hero/vehicle_control_cmd', 10)

    def _on_imu(self, msg):
        try:
            self._car_heading_deg = quat_to_yaw_deg(msg.orientation)
            # CARLA ENU: +ve Z angular velocity is LEFT turn. We want +ve to be RIGHT turn.
            raw_yaw = -math.degrees(msg.angular_velocity.z)
            self._actual_yaw_rate = raw_yaw
            
            # Smooth the IMU yaw rate to prevent D-term chatter
            if not self._imu_ok:
                self._smoothed_yaw_rate = raw_yaw
                self._imu_ok = True
            else:
                self._smoothed_yaw_rate = (IMU_EMA_ALPHA * raw_yaw) + ((1 - IMU_EMA_ALPHA) * self._smoothed_yaw_rate)
                
        except Exception as e:
            self.get_logger().error(f'IMU parse error: {e}')
            self._imu_ok = False

    def _on_image(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            mask = self._segment(img)
            
            if mask is None:
                self._send_control(self.motor.hold())
                return

            road_heading_raw = estimate_road_heading(mask)
            offset, road_cx, img_cx = find_road_center(mask)

            if offset is None or road_heading_raw is None:
                self._send_control(self.motor.hold())
                self._draw(img, mask, None, None, None)
                return

            # Apply Low-Pass Filter (EMA) to reduce mask noise
            if not self._initialized_ema:
                self._ema_offset = offset
                self._ema_heading = road_heading_raw
                self._initialized_ema = True
            else:
                self._ema_offset = (EMA_ALPHA * offset) + ((1 - EMA_ALPHA) * self._ema_offset)
                self._ema_heading = (EMA_ALPHA * road_heading_raw) + ((1 - EMA_ALPHA) * self._ema_heading)

            self._road_heading_deg = self._ema_heading

            # --- PID TIME CALCULATION ---
            now = time.time()
            dt = now - self._prev_time if self._prev_time else 0.1
            if dt <= 0 or dt > 1.0: dt = 0.1
            self._prev_time = now

            # --- PID LOGIC ---
            # Composite error: aligned road heading + penalize cross-track error
            raw_error = self._road_heading_deg + (K_OFFSET * self._ema_offset)

            # Apply Heading Deadband to prevent micro-hunting for perfect center
            if abs(raw_error) < HEADING_DEADBAND:
                self._error_angle = 0.0
                # CRITICAL: Bleed off the old integral error so it doesn't keep the motor running!
                self._integral_error *= 0.8  
            else:
                self._error_angle = raw_error
                self._integral_error += self._error_angle * dt
                self._integral_error = max(-20.0, min(20.0, self._integral_error))  # Anti-windup

            # D-term uses internal yaw rate (negative of actual yaw rate)
            # Apply Yaw Rate Deadband to completely ignore microscopic IMU sensor noise!
            if abs(self._smoothed_yaw_rate) < YAW_RATE_DEADBAND:
                effective_yaw_rate = 0.0
            else:
                effective_yaw_rate = self._smoothed_yaw_rate

            p_term = K_P * self._error_angle
            i_term = K_I * self._integral_error
            d_term = -K_D * effective_yaw_rate
            
            self._pid_output = p_term + i_term + d_term

            # --- INNER LOOP (Motor Control) ---
            actual_steer_deg = self.motor.update(self._pid_output)

            self._send_control(actual_steer_deg)
            self._draw(img, mask, offset, road_cx, img_cx)

        except Exception as e:
            self.get_logger().error(f'Image error: {e}')

    def _segment(self, img):
        if self.model is None: return None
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

    # ── Visualization ─────────────────────────────────────────────

    def _draw(self, img, mask, offset, road_cx, img_cx):
        vis = img.copy()
        h, w = vis.shape[:2]

        overlay = np.zeros_like(vis)
        overlay[mask > 127] = (0, 180, 60)
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.35, 0)

        icx = int(w / 2)
        top = int(h * 0.4)
        bot = int(h * 0.88)

        # Centerline only (no more deadband zones)
        cv2.line(vis, (icx, top), (icx, bot), (255, 255, 255), 1)

        if road_cx is not None:
            cv2.line(vis, (int(road_cx), top), (int(road_cx), bot), (0, 255, 0), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y_hud = HUD_H + 30
        
        cv2.putText(vis, f'Offset: {offset:+.0f} px' if offset is not None else 'No road',
                    (10, y_hud), font, 0.55, (255, 255, 255), 1); y_hud += 25
        cv2.putText(vis, f'Error Angle: {self._error_angle:+.1f} deg',
                    (10, y_hud), font, 0.55, (0, 255, 255), 1); y_hud += 25
        cv2.putText(vis, f'PID Out: {self._pid_output:+.2f}',
                    (10, y_hud), font, 0.55, (200, 200, 255), 1); y_hud += 25
        cv2.putText(vis, f'Act YawRate: {self._actual_yaw_rate:+.1f} d/s',
                    (10, y_hud), font, 0.55, (0, 255, 0), 1); y_hud += 25
        
        motor_names = {49: 'LEFT', 50: 'STOP', 51: 'RIGHT'}
        cv2.putText(vis, f'Motor: {self.motor.motor} ({motor_names.get(self.motor.motor)})',
                    (10, y_hud), font, 0.55, (255, 200, 0), 1)

        self._draw_heading_strip(vis, w)
        self._draw_compass(vis, w)

        cv2.imshow('Cascade Controller', vis)
        cv2.waitKey(1)

    def _draw_heading_strip(self, vis, w):
        font = cv2.FONT_HERSHEY_SIMPLEX
        strip = vis[0:HUD_H, 0:w].copy()
        cv2.rectangle(strip, (0, 0), (w, HUD_H), (20, 20, 20), -1)
        vis[0:HUD_H, 0:w] = cv2.addWeighted(vis[0:HUD_H, 0:w], 0.3, strip, 0.7, 0)

        for x_sep in [w // 3, 2 * w // 3]:
            cv2.line(vis, (x_sep, 5), (x_sep, HUD_H - 5), (80, 80, 80), 1)

        if self._car_heading_deg is not None:
            if not hasattr(self, '_initial_heading'):
                self._initial_heading = self._car_heading_deg
            rel_heading = self._car_heading_deg - self._initial_heading
            if rel_heading > 180: rel_heading -= 360
            elif rel_heading < -180: rel_heading += 360
            car_str = f'Car: {rel_heading:+.1f} deg'
            car_color = (255, 255, 255)
        else:
            car_str = 'Car: ---'
            car_color = (100, 100, 100)
        cv2.putText(vis, car_str, (10, 32), font, 0.58, car_color, 1, cv2.LINE_AA)

        col2_x = w // 3 + 15
        if self._road_heading_deg is not None:
            road_str = f'Road: {self._road_heading_deg:+.1f} deg'
            road_color = (0, 255, 120)
        else:
            road_str = 'Road: ---'
            road_color = (100, 100, 100)
        cv2.putText(vis, road_str, (col2_x, 32), font, 0.58, road_color, 1, cv2.LINE_AA)

        col3_x = 2 * w // 3 + 15
        if self._imu_ok:
            cv2.putText(vis, 'IMU: OK', (col3_x, 32), font, 0.58, (0, 220, 0), 1, cv2.LINE_AA)
        else:
            cv2.putText(vis, 'IMU: NO', (col3_x, 32), font, 0.58, (0, 0, 220), 1, cv2.LINE_AA)

    def _draw_compass(self, vis, w):
        cx = w - COMPASS_R - COMPASS_MARGIN - 5
        cy = HUD_H + COMPASS_R + COMPASS_MARGIN

        cv2.circle(vis, (cx, cy), COMPASS_R + 2, (30, 30, 30), -1)
        cv2.circle(vis, (cx, cy), COMPASS_R, (60, 60, 60), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX

        def draw_arrow(angle_deg, color, thickness=2, tip_len=0.35):
            rad = math.radians(angle_deg - 90)
            tip_x = int(cx + (COMPASS_R - 8) * math.cos(rad))
            tip_y = int(cy + (COMPASS_R - 8) * math.sin(rad))
            tail_x = int(cx - (COMPASS_R // 3) * math.cos(rad))
            tail_y = int(cy - (COMPASS_R // 3) * math.sin(rad))
            cv2.arrowedLine(vis, (tail_x, tail_y), (tip_x, tip_y), color, thickness, tipLength=tip_len, line_type=cv2.LINE_AA)

        if self._road_heading_deg is not None:
            draw_arrow(self._road_heading_deg, (0, 220, 80), thickness=2)

        draw_arrow(0.0, (200, 200, 200), thickness=3)
        cv2.circle(vis, (cx, cy), 4, (255, 255, 0), -1)

        leg_y = cy + COMPASS_R + 15
        cv2.putText(vis, 'Car', (cx - COMPASS_R, leg_y), font, 0.38, (200, 200, 200), 1)
        cv2.putText(vis, 'Road', (cx + 5, leg_y), font, 0.38, (0, 220, 80), 1)


def main(args=None):
    rclpy.init(args=args)
    node = CarlaCascadeDriver()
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
