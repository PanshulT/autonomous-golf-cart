#!/usr/bin/env python3
"""
CARLA Final Driver — Software PWM + PID Road-Center Follower
=============================================================
Uses YOLO segmentation to find road center, then a PID controller
computes a duty cycle which drives a Software PWM steering loop.

PID error = road_center_px - image_center_px  (positive = road is RIGHT)
D-term   = rate of change of offset (no IMU needed)

Motor protocol: 49=left, 50=stop, 51=right (discrete 35ms pulses)
Serial: *A{a}B{throttle}C{c}D{steering}E{li}F{horn}G{light}H{ri}I{brake}J{reverse}#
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
import time
import os
import serial
import argparse
from collections import deque

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# ── Constants ────────────────────────────────────────────────────────
MAX_STEER_DEG   = 20.0

# PID gains
K_P             = 0.016    # proportional gain (deg per px of offset)
K_I             = 0.0005    # integral gain
K_D             = 0.05      # derivative gain (rate of change of offset)
PID_DEADBAND    = 0.1       # duty below this → no output
INTEGRAL_LIMIT  = 50.0      # anti-windup clamp

# EMA smoothing
EMA_ALPHA       = 0.3       # smoothing for offset input

# Software PWM
PWM_PERIOD_S    = 0.150     # PWM cycle period (150ms)

# Hardware pulse constraints
PULSE_MS        = 35.0      # minimum motor pulse duration (ms)
DEG_PER_PULSE   = 0.45      # simulated angle change per pulse

MOTOR_RIGHT     = 51
MOTOR_LEFT      = 49
MOTOR_STOP      = 50

TARGET_SPEED_KMH = 5.0
THROTTLE         = 0.4


# Serial config
SERIAL_PORT     = '/dev/ttyUSB0'
SERIAL_BAUD     = 9600
SERIAL_ENABLED  = True
TARGET_THROTTLE = 70


# ── Serial Command Builder ──────────────────────────────────────────

def build_serial_command(
    a_val=0, b_throttle=50, c_val=0, d_steering=50,
    e_left_indicator=0, f_horn=0, g_light=0,
    h_right_indicator=0, i_brake=0, j_reverse=0
):
    """Build drivebywire serial command string."""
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


# ── Road-Center Finder ──────────────────────────────────────────────

def find_road_center(mask, scan_rows=5):
    """Find road center offset from image center.

    offset_px > 0 → road center is RIGHT of car
    offset_px < 0 → road center is LEFT of car
    """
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


# ── Discrete-Pulse Motor State Machine ──────────────────────────────

class MotorSteering:
    """Discrete-pulse hardware abstraction.

    Strict lifecycle:  IDLE → PULSING (35ms) → STOPPING → IDLE
    Motor 50 = STOP = freeze wheel where it is.
    Motor 51 = turn right for one pulse.
    Motor 49 = turn left for one pulse.
    """
    _IDLE     = 'IDLE'
    _PULSING  = 'PULSING'
    _STOPPING = 'STOPPING'

    def __init__(self):
        self.motor = MOTOR_STOP
        self._phase = self._IDLE
        self._pulse_start_ms = 0.0
        self.simulated_angle = 0.0      # estimated wheel angle (degrees)

    def tick(self):
        """Call every loop — enforces the 35ms pulse then auto-stops."""
        if self._phase == self._PULSING:
            now_ms = time.time() * 1000.0
            if (now_ms - self._pulse_start_ms) >= PULSE_MS:
                self.motor = MOTOR_STOP
                self._phase = self._STOPPING
        elif self._phase == self._STOPPING:
            self._phase = self._IDLE
        return self.motor

    @property
    def is_idle(self):
        return self._phase == self._IDLE

    def hold(self):
        """Immediately stop motor — wheel stays at current angle."""
        self.motor = MOTOR_STOP
        self._phase = self._IDLE

    def pulse_right(self):
        """Fire one right pulse (only from IDLE)."""
        if self._phase != self._IDLE:
            return False
        self.motor = MOTOR_RIGHT
        self._phase = self._PULSING
        self._pulse_start_ms = time.time() * 1000.0
        self.simulated_angle = min(MAX_STEER_DEG,
                                   self.simulated_angle + DEG_PER_PULSE)
        return True

    def pulse_left(self):
        """Fire one left pulse (only from IDLE)."""
        if self._phase != self._IDLE:
            return False
        self.motor = MOTOR_LEFT
        self._phase = self._PULSING
        self._pulse_start_ms = time.time() * 1000.0
        self.simulated_angle = max(-MAX_STEER_DEG,
                                   self.simulated_angle - DEG_PER_PULSE)
        return True


# ── Main Node ────────────────────────────────────────────────────────

class CarlaFinalDriver(Node):
    def __init__(self, mode='carla'):
        super().__init__('carla_final_driver')
        self.bridge = CvBridge()
        self.mode = mode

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

        # Serial port (only strictly needed for cart, but optional for carla test)
        self.ser = None
        if SERIAL_ENABLED:
            try:
                self.ser = serial.Serial(
                    port=SERIAL_PORT,
                    baudrate=SERIAL_BAUD,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0.05
                )
                self.get_logger().info(
                    f'Serial port {SERIAL_PORT} opened at {SERIAL_BAUD} baud.')
            except Exception as e:
                self.get_logger().warn(
                    f'Serial port failed: {e}. Running without serial output.')
                self.ser = None

        # ── PID state ────────────────────────────────────────────────
        self._ema_offset      = 0.0     # EMA-smoothed offset
        self._initialized_ema = False
        self._prev_offset     = 0.0     # for D-term (d(offset)/dt)
        self._integral_error  = 0.0     # integral accumulator
        self._pid_output      = 0.0     # last PID output (duty cycle)
        self._prev_time       = None    # for dt calculation

        # ── Software PWM state ───────────────────────────────────────
        self._pwm_cycle_start = 0.0

        # ── Visualization & Signals ──────────────────────────────────
        self.history_len = 150
        self.pid_hist = deque(maxlen=self.history_len)
        self.pwm_hist = deque(maxlen=self.history_len)
        self.offset_hist = deque(maxlen=self.history_len)

        self.pid_pub = self.create_publisher(Float32, '/control/pid_signal', 10)
        self.pwm_pub = self.create_publisher(Float32, '/control/pwm_signal', 10)
        self.offset_pub = self.create_publisher(Float32, '/control/offset_signal', 10)


        # ── ROS2 subs/pubs ───────────────────────────────────────────
        self.current_speed_kmh = 0.0
        if self.mode == 'carla':
            rgb_topic = '/carla/hero/rgb/image'
            self.create_subscription(
                Float32, '/carla/hero/speedometer', self._speed_cb, 10)
        else:
            rgb_topic = '/bitsauto/rgb/image'
            
        self.create_subscription(
            Image, rgb_topic,
            self._on_image, qos_profile_sensor_data)

        if self.mode == 'carla':
            self.ctrl_pub = self.create_publisher(
                CarlaEgoVehicleControl,
                '/carla/hero/vehicle_control_cmd', 10)
        else:
            self.ctrl_pub = None

        self.get_logger().info(
            f'Final driver ready (Mode: {self.mode.upper()}, PWM+PID). '
            f'Waiting for images on {rgb_topic} ...')

    def _speed_cb(self, msg):
        self.current_speed_kmh = float(msg.data) * 3.6

    # ── Image callback — PID + PWM loop ──────────────────────────────

    def _on_image(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            # 1. Get road mask
            mask = self._segment(img)
            if mask is None:
                self.motor.hold()
                self._send_commands()
                return

            now = time.time()

            # 2. Find offset
            offset, road_cx, img_cx = find_road_center(mask)

            if offset is None:
                self.motor.hold()
                self._send_commands()
                self._draw(img, mask, None, None, None)
                return

            # 3. EMA-smooth the offset
            if not self._initialized_ema:
                self._ema_offset = offset
                self._prev_offset = offset
                self._initialized_ema = True
            else:
                self._ema_offset = (EMA_ALPHA * offset +
                                    (1 - EMA_ALPHA) * self._ema_offset)

            # 4. PID controller
            dt = now - self._prev_time if self._prev_time else 0.1
            if dt <= 0 or dt > 1.0:
                dt = 0.1
            self._prev_time = now

            error = self._ema_offset

            p_term = K_P * error

            self._integral_error += error * dt
            self._integral_error = max(-INTEGRAL_LIMIT,
                                       min(INTEGRAL_LIMIT,
                                           self._integral_error))
            i_term = K_I * self._integral_error

            d_offset = (self._ema_offset - self._prev_offset) / dt
            d_term = K_D * d_offset
            self._prev_offset = self._ema_offset

            self._pid_output = p_term + i_term + d_term

            # 5. Software PWM
            if self._pwm_cycle_start == 0.0:
                self._pwm_cycle_start = now

            time_in_cycle = now - self._pwm_cycle_start
            if time_in_cycle >= PWM_PERIOD_S:
                self._pwm_cycle_start = now
                time_in_cycle = 0.0

            duty_cycle = min(1.0, abs(self._pid_output))

            if duty_cycle < PID_DEADBAND:
                on_time = 0.0
            else:
                on_time = max(PULSE_MS / 1000.0, duty_cycle * PWM_PERIOD_S)

            if time_in_cycle < on_time:
                if self.motor.is_idle:
                    if self._pid_output > 0:
                        self.motor.pulse_right()
                    else:
                        self.motor.pulse_left()

            # 6. Tick + send
            self.motor.tick()
            self._send_commands()

            # --- Record Signals ---
            self.pid_hist.append(self._pid_output)
            
            pwm_val = 0.0
            if self.motor.motor == MOTOR_RIGHT:
                pwm_val = 1.0
            elif self.motor.motor == MOTOR_LEFT:
                pwm_val = -1.0
            self.pwm_hist.append(pwm_val)
            
            self.offset_hist.append(offset if offset is not None else 0.0)
            
            # --- Publish to ROS2 for rqt_plot ---
            self.pid_pub.publish(Float32(data=float(self._pid_output)))
            self.pwm_pub.publish(Float32(data=float(pwm_val)))
            self.offset_pub.publish(Float32(data=float(offset if offset is not None else 0.0)))

            # 7. Visualize
            self._draw(img, mask, offset, road_cx, img_cx)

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

    def _send_commands(self, brake=False):
        """Send both serial command and CARLA control."""
        d_steering = self.motor.motor
        b_throttle = TARGET_THROTTLE
        i_brake = 0

        serial_cmd = build_serial_command(
            a_val=0,
            b_throttle=b_throttle,
            c_val=0,
            d_steering=d_steering,
            e_left_indicator=0,
            f_horn=0,
            g_light=0,
            h_right_indicator=0,
            i_brake=i_brake,
            j_reverse=0
        )

        if self.ser and self.ser.is_open:
            try:
                self.ser.write(serial_cmd.encode())
                while True:
                    line = self.ser.readline()
                    if not line:
                        break
            except Exception as e:
                self.get_logger().warn(f'Serial write error: {e}')

        # Log
        motor_names = {49: 'L', 50: '-', 51: 'R'}
        self.get_logger().info(
            f'DRIVE D={d_steering}({motor_names.get(d_steering,"?")}) | '
            f'PID={self._pid_output:+.2f} | '
            f'Sim={self.motor.simulated_angle:+.1f}° | '
            f'Spd={self.current_speed_kmh:.1f}km/h',
            throttle_duration_sec=0.5)

        # --- CARLA ---
        if self.ctrl_pub:
            # P controller to maintain TARGET_SPEED_KMH
            speed_error = TARGET_SPEED_KMH - self.current_speed_kmh
            # Basic proportional gain; clips between 0 and 1
            target_t = float(np.clip(speed_error * 0.15, 0.0, 1.0))

            carla_msg = CarlaEgoVehicleControl()
            carla_msg.header = Header()
            carla_msg.header.stamp = self.get_clock().now().to_msg()
            carla_msg.steer = float(np.clip(
                self.motor.simulated_angle / MAX_STEER_DEG, -1.0, 1.0))
            carla_msg.throttle = target_t
            carla_msg.brake = 0.0
            carla_msg.hand_brake = False
            carla_msg.reverse = False
            carla_msg.gear = 1
            carla_msg.manual_gear_shift = False
            self.ctrl_pub.publish(carla_msg)

    # ── Visualization ─────────────────────────────────────────────────

    def _draw(self, img, mask, offset, road_cx, img_cx):
        vis = img.copy()
        h, w = vis.shape[:2]

        # Road mask overlay
        if mask is not None:
            overlay = np.zeros_like(vis)
            overlay[mask > 127] = (0, 180, 60)
            vis = cv2.addWeighted(vis, 1.0, overlay, 0.35, 0)

        icx = int(w / 2)
        top = int(h * 0.4)
        bot = int(h * 0.88)

        # Center line
        cv2.line(vis, (icx, top), (icx, bot), (255, 255, 255), 1)

        # Road center line
        if road_cx is not None:
            rcx = int(road_cx)
            cv2.line(vis, (rcx, top), (rcx, bot), (0, 255, 0), 2)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # ── NORMAL DRIVING HUD ──
        y = 25

        cv2.putText(vis, f'Offset: {offset:+.0f} px' if offset else 'No road',
                    (10, y), font, 0.55, (255, 255, 255), 1)
        y += 25

        pid_color = (0, 200, 255) if abs(self._pid_output) > PID_DEADBAND \
            else (100, 100, 100)
        cv2.putText(vis, f'PID: {self._pid_output:+.3f}',
                    (10, y), font, 0.55, pid_color, 1)
        y += 25

        cv2.putText(vis, f'Wheel: {self.motor.simulated_angle:+.1f} deg',
                    (10, y), font, 0.55, (0, 255, 255), 1)
        y += 25

        motor_names = {49: 'LEFT', 50: 'STOP', 51: 'RIGHT'}
        phase_str = self.motor._phase
        cv2.putText(vis, f'Motor: {self.motor.motor} '
                         f'({motor_names.get(self.motor.motor, "?")}) '
                         f'[{phase_str}]',
                    (10, y), font, 0.55, (255, 200, 0), 1)
        y += 25

        serial_status = ('CONNECTED' if (self.ser and self.ser.is_open)
                         else 'DISCONNECTED')
        serial_color = (0, 255, 0) if serial_status == 'CONNECTED' \
            else (0, 0, 255)
        cv2.putText(vis, f'Serial: {serial_status}',
                    (10, y), font, 0.55, serial_color, 1)


        # Mode indicator
        y += 25
        mode_color = (0, 200, 255) if self.mode == 'carla' else (255, 200, 0)
        cv2.putText(vis, f'Mode: {self.mode.upper()}',
                    (10, y), font, 0.55, mode_color, 1)

        # ── Signals Graph (Top Right) ──
        graph_w = 300
        graph_h = 100
        graph_x = w - graph_w - 10
        graph_y = 10

        cv2.rectangle(vis, (graph_x, graph_y), (graph_x + graph_w, graph_y + graph_h), (30, 30, 30), -1)
        cv2.rectangle(vis, (graph_x, graph_y), (graph_x + graph_w, graph_y + graph_h), (200, 200, 200), 1)

        # Center zero line
        mz = graph_y + graph_h // 2
        cv2.line(vis, (graph_x, mz), (graph_x + graph_w, mz), (100, 100, 100), 1)

        if len(self.pid_hist) > 1:
            def get_pts(hist, scale):
                pts = []
                for i, val in enumerate(hist):
                    px = graph_x + int((i / max(1, len(hist) - 1)) * graph_w)
                    py = mz - int((val / scale) * (graph_h // 2))
                    py = max(graph_y, min(graph_y + graph_h, py))
                    pts.append([px, py])
                return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

            pid_pts = get_pts(self.pid_hist, scale=1.0)
            pwm_pts = get_pts(self.pwm_hist, scale=1.2)
            offset_pts = get_pts(self.offset_hist, scale=100.0)

            cv2.polylines(vis, [offset_pts], False, (0, 150, 0), 1)
            cv2.polylines(vis, [pid_pts], False, (0, 255, 255), 2)
            cv2.polylines(vis, [pwm_pts], False, (255, 255, 0), 1)

            cv2.putText(vis, "PID (+/- 1.0)", (graph_x + 5, graph_y + 15), font, 0.4, (0, 255, 255), 1)
            cv2.putText(vis, "PWM (L/R)", (graph_x + 5, graph_y + 30), font, 0.4, (255, 255, 0), 1)
            cv2.putText(vis, "Offset (+/- 100px)", (graph_x + 5, graph_y + 45), font, 0.4, (0, 150, 0), 1)

        # ── Offset bar (bottom) ──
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
            dot_color = (0, 200, 255) if abs(self._pid_output) > PID_DEADBAND \
                else (0, 255, 0)
            cv2.circle(vis, (ox, bar_y + bar_h // 2), 8, dot_color, -1)

        cv2.imshow('Final Driver (PWM+PID)', vis)
        cv2.waitKey(1)


    def destroy_node(self):
        """Clean shutdown — stop the cart before closing."""
        if self.ser and self.ser.is_open:
            stop_cmd = build_serial_command(
                b_throttle=50, d_steering=50, i_brake=1)
            self.ser.write(stop_cmd.encode())
            time.sleep(0.05)
            self.ser.close()
            self.get_logger().info('Serial port closed. Cart stopped.')
        super().destroy_node()


# ── Entry point ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='CARLA Final Driver (PWM+PID & Intersections)')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--carla', action='store_true', help='CARLA mode')
    group.add_argument('--cart', action='store_true', help='Real cart mode')
    args, remaining = parser.parse_known_args()

    rclpy.init(args=remaining)
    mode = 'carla' if args.carla else 'cart'
    node = CarlaFinalDriver(mode=mode)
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
