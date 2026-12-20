#!/usr/bin/env python3
"""
Rotary Encoder Driver — Cascade PID + Software PWM Road-Centre Follower
========================================================================
Uses YOLO segmentation to find road centre, then a cascade controller
steers toward it using real steering-angle feedback from a rotary encoder.

Outer PID: error = road_center_px − image_center_px → target_angle (°)
Inner PID: error = target_angle − encoder_angle → duty_cycle
Software PWM: duty_cycle → motor ON/OFF scheduling
Speed PI:  error = TARGET_SPEED_KMH − current_speed_kmh → throttle byte

Hardware constraints (real cart):
• Motor 51 = turn right continuously until 50 = stop.
• Motor 49 = turn left continuously until 50 = stop.
• Throttle byte: 50 = neutral/coast, >50 = forward, <50 = braking.

Serial protocol:
*A{a}B{throttle}C{c}D{steering}E{li}F{horn}G{light}H{ri}I{brake}J{reverse}#

Modes:
--carla CARLA simulation (publishes CarlaEgoVehicleControl)
--cart  Real cart (serial + rotary encoder)
"""

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Header

from cv_bridge import CvBridge

import cv2
import numpy as np
import time
import os
import serial
import argparse
from collections import deque

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from carla_msgs.msg import CarlaEgoVehicleControl
except ImportError:
    CarlaEgoVehicleControl = None


# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

MAX_STEER_DEG   = 20.0   # mechanical steering limit (degrees)

# ── Cart Fixed Speed ─────────────────────────────────────────────────
FIXED_THROTTLE  = 75     # fixed throttle byte for cart mode

# ── Outer PID gains (offset_px → target angle) ──────────────────────
# Tuned for 200ms delay: smaller Kp to prevent weave, higher Kd to anticipate
OUTER_KP        = 0.01   # Dropped from 0.03 to drastically shrink target bounds
OUTER_KI        = 0.001
OUTER_KD_SPATIAL= 1.5    # Dropped from 5.0 to suppress 13+ degree D-kicks
MAX_TARGET_DEG  = 6.0    # Hard limit on mathematical target to prevent actuator saturation limit cycles
OUTER_DEADBAND  = 0.5    # target angle below this → 0
OUTER_INT_LIMIT = 80.0   # anti-windup clamp (px·s)

# ── Hysteresis Steering Controller (Inner Loop) ──────────────────────
ANGLE_THRESHOLD_HIGH = 1.0  # Reduced to prevent off-center limit-cycles (must be < 2.4 deg step)
ANGLE_THRESHOLD_LOW  = 0.2  # Stop motor accurately on arrival

# ── EMA smoothing ────────────────────────────────────────────────────
EMA_ALPHA       = 1.0    # 1.0 means disabled. Time-smoothing creates fatal phase lag.

# ── Timing ───────────────────────────────────────────────────────────
CTRL_TICK_MS    = 200.0  # 5 Hz update rate to match 200ms cart limit
SIM_DEG_PER_SEC = 12.0   # simulated turn rate for CARLA (deg/s)

MOTOR_RIGHT = 51
MOTOR_LEFT  = 49
MOTOR_STOP  = 50

# ── Serial config ────────────────────────────────────────────────────
SERIAL_PORT    = '/dev/ttyUSB0'
SERIAL_BAUD    = 9600
SERIAL_ENABLED = True


# ═══════════════════════════════════════════════════════════════════════
# Serial command builder
# ═══════════════════════════════════════════════════════════════════════

def build_serial_command(
    a_val=0, b_throttle=50, c_val=0, d_steering=50,
    e_left_indicator=0, f_horn=0, g_light=0,
    h_right_indicator=0, i_brake=0, j_reverse=0
):
    return (
        f"*A{a_val}"
        f"B{b_throttle}"
        f"C{c_val}"
        f"D{d_steering}"
        f"E{e_left_indicator}"
        f"F{f_horn}"
        f"G{g_light}"
        f"H{h_right_indicator}"
        f"I{i_brake}"
        f"J{j_reverse}#"
    )


# ═══════════════════════════════════════════════════════════════════════
# Road-centre finder
# ═══════════════════════════════════════════════════════════════════════

def find_road_center(mask, scan_rows=5):
    """
    offset_px > 0 → road centre is RIGHT of car.
    slope > 0 → road heading is angled to the RIGHT (meaning car is angled LEFT relative to road)
    """
    h, w = mask.shape[:2]
    img_cx = w / 2.0
    row_positions = np.linspace(int(h * 0.75), int(h * 0.50),
                                scan_rows, dtype=int)
    centers = []
    y_vals = []
    
    for row_y in row_positions:
        if row_y < 0 or row_y >= h:
            continue
        road_px = np.where(mask[row_y, :] > 127)[0]
        if len(road_px) < 10:
            continue
        mid = (road_px[0] + road_px[-1]) / 2.0
        centers.append(mid)
        y_vals.append(row_y)

    if not centers:
        return None, None, None, None

    road_cx = float(np.mean(centers))
    offset  = road_cx - img_cx
    
    # Calculate Spatial Derivative (Slope)
    # Use np.polyfit(y, x, 1). x = m*y + c -> m = dx/dy.
    if len(centers) >= 2:
        m, c = np.polyfit(y_vals, centers, 1)
        # m is (dx / dy). A negative m means road angles right as we look UP the image (y decreases)
        # We want slope > 0 to mean right. So slope = -m
        slope = -m
    else:
        slope = 0.0

    return offset, road_cx, img_cx, slope


# ═══════════════════════════════════════════════════════════════════════
# Motor controller — continuous-run, no delay
# ═══════════════════════════════════════════════════════════════════════

class MotorController:
    """Continuous-run motor abstraction.

    States: STOPPED | TURNING_LEFT | TURNING_RIGHT
    Direction reversal always goes through STOP first (safety).
    """
    STOPPED       = 'STOPPED'
    TURNING_LEFT  = 'TURNING_LEFT'
    TURNING_RIGHT = 'TURNING_RIGHT'

    def __init__(self):
        self.state           = self.STOPPED
        self.motor           = MOTOR_STOP
        self.simulated_angle = 0.0  # for CARLA mode fallback

    def command_right(self):
        """Start turning right (continuous). Returns True if sent."""
        if self.state == self.TURNING_LEFT:
            self.command_stop()
            return False  # caller retries next tick
        self.motor = MOTOR_RIGHT
        self.state = self.TURNING_RIGHT
        return True

    def command_left(self):
        """Start turning left (continuous). Returns True if sent."""
        if self.state == self.TURNING_RIGHT:
            self.command_stop()
            return False
        self.motor = MOTOR_LEFT
        self.state = self.TURNING_LEFT
        return True

    def command_stop(self):
        """Stop the motor."""
        self.motor = MOTOR_STOP
        self.state = self.STOPPED

    def update_simulated_angle(self, dt):
        """Track a simulated angle for CARLA (no encoder)."""
        if self.state == self.TURNING_RIGHT:
            self.simulated_angle = min(MAX_STEER_DEG,
                                       self.simulated_angle + SIM_DEG_PER_SEC * dt)
        elif self.state == self.TURNING_LEFT:
            self.simulated_angle = max(-MAX_STEER_DEG,
                                       self.simulated_angle - SIM_DEG_PER_SEC * dt)



# ═══════════════════════════════════════════════════════════════════════
# Main Node
# ═══════════════════════════════════════════════════════════════════════

class RotaryEncoderDriver(Node):
    def __init__(self, mode='carla'):
        super().__init__('rotary_encoder_driver')
        self.bridge = CvBridge()
        self.mode   = mode

        # ── YOLO model ────────────────────────────────────────────────
        model_path = os.path.expanduser(
            os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt')))
        if YOLO and os.path.exists(model_path):
            self.model = YOLO(model_path)
            self.get_logger().info('YOLO loaded.')
        else:
            self.model = None
            self.get_logger().error('YOLO not available!')

        # ── Controllers ───────────────────────────────────────────────
        self.motor = MotorController()
        self.current_speed_kmh = 0.0

        # ── Speed subscription ────────────────────────────────────────
        # CARLA: /carla/hero/speedometer (m/s → converted to km/h)
        # Cart : /bitsauto/speed         (expected in km/h directly)
        if self.mode == 'carla':
            self.create_subscription(
                Float32, '/carla/hero/speedometer',
                self._speed_cb_carla, 10)
        else:
            self.create_subscription(
                Float32, '/bitsauto/speed', self._speed_cb_cart, 10)

        # ── Serial port (cart mode) ──────────────────────────────────
        self.ser = None
        if SERIAL_ENABLED:
            try:
                self.ser = serial.Serial(
                    port=SERIAL_PORT, baudrate=SERIAL_BAUD,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.05)
                self.get_logger().info(
                    f'Serial port {SERIAL_PORT} opened at {SERIAL_BAUD} baud.')
            except Exception as e:
                self.get_logger().warn(
                    f'Serial port failed: {e}. Running without serial.')
                self.ser = None

        # ── Encoder angle ─────────────────────────────────────────────
        self.encoder_angle      = 0.0   # degrees (+right / -left)
        self._encoder_received  = False
        self.create_subscription(
            Float32, '/steering/angle',
            self._encoder_cb, 10)

        # ── Outer PID state (offset_px → target_angle) ───────────────
        self._ema_offset       = 0.0
        self._ema_init         = False
        self._outer_prev_err   = 0.0
        self._outer_integral   = 0.0
        self._target_angle     = 0.0
        self._prev_outer_time  = None

        # ── Controllers ───────────────────────────────────────────────
        # Note: Outer PI is instantiated but inner hysteresis has no persistent state
        # other than motor.state and simulated_angle
        self._prev_inner_time = None

        # ── Viz / signal history ──────────────────────────────────────
        self.hist_len   = 150
        self.offset_hist  = deque(maxlen=self.hist_len)
        self.outer_hist   = deque(maxlen=self.hist_len)
        self.inner_hist   = deque(maxlen=self.hist_len)
        self.angle_hist   = deque(maxlen=self.hist_len)
        self.speed_hist   = deque(maxlen=self.hist_len)

        self.pid_pub    = self.create_publisher(Float32, '/control/pid_signal',      10)
        self.offset_pub = self.create_publisher(Float32, '/control/offset_signal',   10)
        self.angle_pub  = self.create_publisher(Float32, '/control/steering_angle',  10)
        self.speed_pub  = self.create_publisher(Float32, '/control/current_speed',   10)
        self.throt_pub  = self.create_publisher(Float32, '/control/throttle_effort', 10)

        # ── Camera subscription ───────────────────────────────────────
        rgb_topic = ('/carla/hero/rgb/image' if self.mode == 'carla'
                     else '/bitsauto/rgb/image')
        self.create_subscription(
            Image, rgb_topic,
            self._on_image, qos_profile_sensor_data)

        # ── CARLA publisher ───────────────────────────────────────────
        if self.mode == 'carla' and CarlaEgoVehicleControl is not None:
            self.ctrl_pub = self.create_publisher(
                CarlaEgoVehicleControl,
                '/carla/hero/vehicle_control_cmd', 10)
        else:
            self.ctrl_pub = None

        # ── Control timer ─────────────────────────────────────────────
        self._ctrl_timer = self.create_timer(
            CTRL_TICK_MS / 1000.0, self._control_tick)

        self.get_logger().info(
            f'Rotary Encoder Driver ready (mode={self.mode.upper()}). '
            f'Camera={rgb_topic}  Fixed Delay={CTRL_TICK_MS}ms')

    # ── Speed callbacks ────────────────────────────────────────────────

    def _speed_cb_carla(self, msg):
        """CARLA speedometer publishes in m/s."""
        self.current_speed_kmh = float(msg.data) * 3.6

    def _speed_cb_cart(self, msg):
        """Cart speed topic is expected in km/h."""
        self.current_speed_kmh = float(msg.data)

    def _encoder_cb(self, msg):
        self.encoder_angle     = float(msg.data)
        self._encoder_received = True

    # ══════════════════════════════════════════════════════════════════
    # Image callback — outer PID only (vision → target angle)
    # ══════════════════════════════════════════════════════════════════

    def _on_image(self, msg):
        try:
            img  = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            mask = self._segment(img)
            if mask is None:
                return

            now    = time.time()
            offset, road_cx, img_cx, slope = find_road_center(mask)

            if offset is None:
                self._target_angle = 0.0
                self._draw(img, mask, None, None, None, None)
                return

            # EMA-smooth
            if not self._ema_init:
                self._ema_offset    = offset
                self._outer_prev_err = offset
                self._ema_init      = True
            else:
                self._ema_offset = (EMA_ALPHA * offset
                                    + (1 - EMA_ALPHA) * self._ema_offset)

            dt = now - self._prev_outer_time if self._prev_outer_time else 0.1
            if dt <= 0 or dt > 1.0:
                dt = 0.1
            self._prev_outer_time = now

            error = self._ema_offset

            # P (Lateral Error)
            p = OUTER_KP * error
            
            # I
            self._outer_integral += error * dt
            self._outer_integral  = max(-OUTER_INT_LIMIT,
                                        min(OUTER_INT_LIMIT, self._outer_integral))
            i = OUTER_KI * self._outer_integral
            
            # D (Heading Error via Spatial Derivative / Stanley Theory)
            d = OUTER_KD_SPATIAL * slope
            self._outer_prev_err = error

            raw = p + i + d

            if abs(raw) < OUTER_DEADBAND:
                self._target_angle = 0.0
            else:
                self._target_angle = max(-MAX_TARGET_DEG,
                                         min(MAX_TARGET_DEG, raw))

            self.offset_hist.append(offset)
            self.outer_hist.append(self._target_angle)
            self.offset_pub.publish(Float32(data=float(offset)))
            self.pid_pub.publish(Float32(data=float(self._target_angle)))

            self._draw(img, mask, offset, road_cx, img_cx, slope)

        except Exception as e:
            self.get_logger().error(f'Image callback error: {e}')

    # ══════════════════════════════════════════════════════════════════
    # Control tick — inner PID + PWM + motor + speed PI
    # ══════════════════════════════════════════════════════════════════

    def _control_tick(self):
        now = time.time()

        # Use encoder when available, otherwise simulated (CARLA fallback)
        current_angle = (self.encoder_angle if self._encoder_received
                         else self.motor.simulated_angle)

        # ── Inner PID: (target_angle − current_angle) → duty_cycle ──
        angle_error = self._target_angle - current_angle

        dt = (now - self._prev_inner_time) if self._prev_inner_time else 0.2
        if dt <= 0 or dt > 2.0:
            dt = 0.2
        self._prev_inner_time = now

        # ── Hysteresis Steer Control (Discrete 5Hz) ───────────────────
        # Since commands are sent every 200ms, continuous PWM is impossible.
        # We use a state-aware hysteresis to prevent chattering.
        if self.motor.state == self.motor.STOPPED:
            if angle_error > ANGLE_THRESHOLD_HIGH:
                self.motor.command_right()
            elif angle_error < -ANGLE_THRESHOLD_HIGH:
                self.motor.command_left()
        elif self.motor.state == self.motor.TURNING_RIGHT:
            # Stop if error drops below the low threshold
            if angle_error < ANGLE_THRESHOLD_LOW:
                self.motor.command_stop()
        elif self.motor.state == self.motor.TURNING_LEFT:
            if angle_error > -ANGLE_THRESHOLD_LOW:
                self.motor.command_stop()

        self.motor.update_simulated_angle(dt)

        # ── Send to hardware / sim ────────────────────────────────────
        self._send_commands()

        # ── Record & publish diagnostics ──────────────────────────────
        self.inner_hist.append(angle_error)
        self.angle_hist.append(current_angle)
        self.speed_hist.append(self.current_speed_kmh)
        self.angle_pub.publish(Float32(data=float(current_angle)))
        self.speed_pub.publish(Float32(data=float(self.current_speed_kmh)))
        self.throt_pub.publish(Float32(data=float(FIXED_THROTTLE)))

    # ══════════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════════

    def _segment(self, img):
        if self.model is None:
            return None
        results = self.model.predict(img, conf=0.85, verbose=False)[0]
        h, w    = img.shape[:2]
        mask    = np.zeros((h, w), dtype=np.uint8)
        if results.masks is not None:
            for m in results.masks.data:
                m_np = m.cpu().numpy().astype(np.uint8)
                m_np = cv2.resize(m_np, (w, h),
                                  interpolation=cv2.INTER_NEAREST)
                mask = cv2.bitwise_or(mask, m_np * 255)
        return mask

    def _send_commands(self):
        d_steering = self.motor.motor

        # ── Cart: Fixed Throttle ──────────────────────────────────────
        b_throttle = FIXED_THROTTLE
        i_brake    = 0

        cmd = build_serial_command(
            a_val=0, b_throttle=b_throttle, c_val=0,
            d_steering=d_steering,
            e_left_indicator=0, f_horn=0, g_light=0,
            h_right_indicator=0, i_brake=i_brake, j_reverse=0)

        if self.ser and self.ser.is_open:
            try:
                self.ser.write(cmd.encode())
                while True:
                    line = self.ser.readline()
                    if not line:
                        break
            except Exception as e:
                self.get_logger().warn(f'Serial write error: {e}')

        # ── Logging ───────────────────────────────────────────────────
        motor_names = {49: 'L', 50: '-', 51: 'R'}
        enc_str = (f'{self.encoder_angle:+.1f}°(enc)'
                   if self._encoder_received
                   else f'{self.motor.simulated_angle:+.1f}°(sim)')

        status_str = "BRIDGE-SPEED" if self.ctrl_pub else f"CART-THR={b_throttle}"
        
        # Calculate angle error dynamically for logging
        error = self._target_angle - (self.encoder_angle if self._encoder_received else self.motor.simulated_angle)

        self.get_logger().info(
            f'D={d_steering}({motor_names.get(d_steering, "?")}) | '
            f'tgt={self._target_angle:+.1f}° | act={enc_str} | '
            f'err={error:+.1f}° | {self.motor.state} | '
            f'spd={self.current_speed_kmh:.1f} km/h | '
            f'{status_str}',
            throttle_duration_sec=0.2)

        # ── CARLA: Steering Only (Bridge handles 10 km/h) ──────────────
        if self.ctrl_pub:
            steer_angle = (self.encoder_angle if self._encoder_received
                           else self.motor.simulated_angle)

            carla_msg                   = CarlaEgoVehicleControl()
            carla_msg.header            = Header()
            carla_msg.header.stamp      = self.get_clock().now().to_msg()
            carla_msg.steer             = float(np.clip(
                                              steer_angle / MAX_STEER_DEG, -1.0, 1.0))
            carla_msg.throttle          = 0.0   # Let bridge handle it
            carla_msg.brake             = 0.0
            carla_msg.hand_brake        = False
            carla_msg.reverse           = False
            carla_msg.gear              = 1
            carla_msg.manual_gear_shift = False
            self.ctrl_pub.publish(carla_msg)

    # ══════════════════════════════════════════════════════════════════
    # Visualization
    # ══════════════════════════════════════════════════════════════════

    def _draw(self, img, mask, offset, road_cx, img_cx, slope):
        vis = img.copy()
        h, w = vis.shape[:2]

        if mask is not None:
            overlay = np.zeros_like(vis)
            overlay[mask > 127] = (0, 180, 60)
            vis = cv2.addWeighted(vis, 1.0, overlay, 0.35, 0)

        icx      = int(w / 2)
        top, bot = int(h * 0.4), int(h * 0.88)

        cv2.line(vis, (icx, top), (icx, bot), (255, 255, 255), 1)
        if road_cx is not None:
            cv2.line(vis, (int(road_cx), top), (int(road_cx), bot),
                     (0, 255, 0), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y    = 25

        cv2.putText(vis,
                    f'Offset: {offset:+.0f} px' if offset else 'No road',
                    (10, y), font, 0.55, (255, 255, 255), 1)
        y += 25
        
        cv2.putText(vis,
                    f'Slope (Spatial D): {slope:+.3f}' if slope is not None else 'No slope',
                    (10, y), font, 0.55, (100, 255, 100), 1)
        y += 25

        cv2.putText(vis, f'Target: {self._target_angle:+.1f} deg',
                    (10, y), font, 0.55, (0, 200, 255), 1)
        y += 25

        enc_str = (f'{self.encoder_angle:+.1f} (enc)'
                   if self._encoder_received
                   else f'{self.motor.simulated_angle:+.1f} (sim)')
        cv2.putText(vis, f'Actual: {enc_str} deg',
                    (10, y), font, 0.55, (0, 255, 255), 1)
        y += 25

        cv2.putText(vis, f'Sys: Discrete (5 Hz)',
                    (10, y), font, 0.55, (255, 200, 0), 1)
        y += 25

        motor_names = {49: 'LEFT', 50: 'STOP', 51: 'RIGHT'}
        cv2.putText(vis,
                    f'Motor: {self.motor.motor} '
                    f'({motor_names.get(self.motor.motor, "?")}) '
                    f'[{self.motor.state}]',
                    (10, y), font, 0.55, (255, 200, 0), 1)
        y += 25

        # ── Speed HUD ─────────────────────────────────────────────────
        spd_color = (0, 255, 0)
        cv2.putText(vis,
                    f'Speed: {self.current_speed_kmh:.1f} km/h',
                    (10, y), font, 0.55, spd_color, 1)
        y += 25

        cv2.putText(vis, f'Throttle: {FIXED_THROTTLE}',
                    (10, y), font, 0.55, (200, 200, 0), 1)
        y += 25

        serial_status = ('CONNECTED' if (self.ser and self.ser.is_open)
                         else 'DISCONNECTED')
        serial_color  = (0, 255, 0) if serial_status == 'CONNECTED' \
                        else (0, 0, 255)
        cv2.putText(vis, f'Serial: {serial_status}',
                    (10, y), font, 0.55, serial_color, 1)
        y += 25

        mode_color = (0, 200, 255) if self.mode == 'carla' else (255, 200, 0)
        cv2.putText(vis, f'Mode: {self.mode.upper()}',
                    (10, y), font, 0.55, mode_color, 1)

        # ── Signals graph (top right) ─────────────────────────────────
        gw, gh = 300, 140           # slightly taller to fit speed trace
        gx     = w - gw - 10
        gy     = 10
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (30, 30, 30), -1)
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (200, 200, 200), 1)
        mz = gy + gh // 2
        cv2.line(vis, (gx, mz), (gx + gw, mz), (100, 100, 100), 1)

        def graph_pts(hist, scale):
            pts = []
            for idx, val in enumerate(hist):
                px = gx + int((idx / max(1, len(hist) - 1)) * gw)
                py = mz - int((val / scale) * (gh // 2))
                py = max(gy, min(gy + gh, py))
                pts.append([px, py])
            return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

        if len(self.offset_hist) > 1:
            cv2.polylines(vis,
                          [graph_pts(self.offset_hist, 100.0)],
                          False, (0, 150, 0), 1)
        if len(self.outer_hist) > 1:
            cv2.polylines(vis,
                          [graph_pts(self.outer_hist, MAX_STEER_DEG)],
                          False, (0, 255, 255), 2)
        if len(self.inner_hist) > 1:
            cv2.polylines(vis,
                          [graph_pts(self.inner_hist, 1.0)],
                          False, (255, 255, 0), 1)
        if len(self.angle_hist) > 1:
            cv2.polylines(vis,
                          [graph_pts(self.angle_hist, MAX_STEER_DEG)],
                          False, (255, 100, 255), 1)
        if len(self.speed_hist) > 1:
            # Speed trace: full-scale = 15.0 km/h
            cv2.polylines(vis,
                          [graph_pts(self.speed_hist, 15.0)],
                          False, (0, 200, 200), 1)

        cv2.putText(vis, 'Offset',   (gx + 5, gy + 15), font, 0.35, (0, 150, 0),   1)
        cv2.putText(vis, 'Target',   (gx + 5, gy + 28), font, 0.35, (0, 255, 255), 1)
        cv2.putText(vis, 'Angle Err',(gx + 5, gy + 41), font, 0.35, (255, 255, 0), 1)
        cv2.putText(vis, 'Encoder',  (gx + 5, gy + 54), font, 0.35, (255, 100, 255), 1)
        cv2.putText(vis, 'Speed',    (gx + 5, gy + 67), font, 0.35, (0, 200, 200), 1)

        # ── Offset bar (bottom) ───────────────────────────────────────
        bar_y = h - 30
        bar_h = 20
        cv2.rectangle(vis, (0, bar_y), (w, bar_y + bar_h), (40, 40, 40), -1)
        cv2.line(vis, (icx, bar_y), (icx, bar_y + bar_h),
                 (255, 255, 255), 2)
        db_px = 20
        cv2.rectangle(vis, (icx - db_px, bar_y),
                      (icx + db_px, bar_y + bar_h), (0, 80, 0), -1)

        if offset is not None:
            ox = int(icx + offset)
            ox = max(5, min(w - 5, ox))
            dot_color = (0, 255, 0)
            cv2.circle(vis, (ox, bar_y + bar_h // 2), 8, dot_color, -1)

        cv2.imshow('Rotary Encoder Driver', vis)
        cv2.waitKey(1)

    # ══════════════════════════════════════════════════════════════════
    # Shutdown
    # ══════════════════════════════════════════════════════════════════

    def destroy_node(self):
        if self.ser and self.ser.is_open:
            stop_cmd = build_serial_command(
                b_throttle=50, d_steering=MOTOR_STOP, i_brake=1)
            self.ser.write(stop_cmd.encode())
            time.sleep(0.05)
            self.ser.close()
            self.get_logger().info('Serial port closed. Cart stopped.')
        super().destroy_node()


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Rotary Encoder Driver (Cascade PID + PWM + Speed PI)')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--carla', action='store_true', help='CARLA sim mode')
    group.add_argument('--cart',  action='store_true', help='Real cart mode')
    args, remaining = parser.parse_known_args()

    rclpy.init(args=remaining)
    mode = 'carla' if args.carla else 'cart'
    node = RotaryEncoderDriver(mode=mode)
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