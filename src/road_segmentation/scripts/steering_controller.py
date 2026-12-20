#!/usr/bin/env python3
"""
Steering Controller Node
========================
Subscribes to camera images, runs YOLO road segmentation, calculates
lateral error between road center and image center, and outputs
time-based steering pulse commands.

Architecture:
  [Camera] -> [SteeringController] -> /cart/pulse_cmd -> [DriveBridge]

The physical cart's steering only supports:
  - "Turn fully left"  for N ms
  - "Turn fully right" for N ms
  - "Stop turning"

This controller maps the vision-based lateral error to pulse durations
(50ms min to 4000ms max) and tracks estimated wheel position via a tally.
"""

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
from ultralytics import YOLO


# =============================================================================
# Road Segmentation
# =============================================================================

class RoadSegmentor:
    """Runs YOLO segmentation to produce a binary road mask."""

    def __init__(self, model_path=None, conf_thresh=0.85):
        model_path = model_path or os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt'))
        expanded = os.path.expanduser(model_path)
        print(f'[RoadSegmentor] Loading model from: {expanded}')
        if not os.path.isfile(expanded):
            print(f'[RoadSegmentor] ERROR: Model file not found at {expanded}')
        self.model = YOLO(expanded)
        self.conf_thresh = conf_thresh
        print(f'[RoadSegmentor] Model loaded, conf_thresh={conf_thresh}')

    def get_mask(self, image):
        results = self.model.predict(image, conf=self.conf_thresh, verbose=False)[0]
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if results.masks is not None:
            for m in results.masks.data:
                m_np = m.cpu().numpy().astype(np.uint8)
                m_np = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = cv2.bitwise_or(mask, m_np)
            return mask
        return None


# =============================================================================
# Steering Controller Node
# =============================================================================

class SteeringController(Node):
    """
    Vision-based steering controller that outputs time-based pulse commands.

    Calculates lateral error from road segmentation, maps it to a pulse
    duration (direction + ms), and tracks estimated wheel position via
    a tally system (0 = center, ±full_lock_ms = full lock).
    """

    def __init__(self):
        super().__init__('steering_controller')

        # ----- Parameters -----
        self.declare_parameter('camera_topic', '/carla/hero/actor111/image')
        self.declare_parameter('model_path', os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt')))
        self.declare_parameter('deadband', 0.08)
        self.declare_parameter('min_pulse_ms', 50)
        self.declare_parameter('max_pulse_ms', 4000)
        self.declare_parameter('full_lock_ms', 2000.0)
        self.declare_parameter('roi_bottom_pct', 40.0)
        self.declare_parameter('control_rate_hz', 10.0)
        self.declare_parameter('show_display', True)

        camera_topic = self.get_parameter('camera_topic').value
        model_path = self.get_parameter('model_path').value
        self.deadband = self.get_parameter('deadband').value
        self.min_pulse_ms = self.get_parameter('min_pulse_ms').value
        self.max_pulse_ms = self.get_parameter('max_pulse_ms').value
        self.full_lock_ms = self.get_parameter('full_lock_ms').value
        self.roi_bottom_pct = self.get_parameter('roi_bottom_pct').value
        control_rate = self.get_parameter('control_rate_hz').value
        self.show_display = self.get_parameter('show_display').value

        # ----- Segmentation model -----
        self.get_logger().info(f'[INIT] Loading YOLO model: {model_path}')
        self.segmentor = RoadSegmentor(model_path)
        self.cv_bridge = CvBridge()
        self.get_logger().info('[INIT] YOLO model loaded successfully')

        # ----- Wheel position tally (ms from center) -----
        # -full_lock_ms = full left, 0 = center, +full_lock_ms = full right
        self.wheel_position_ms = 0.0

        # ----- Pulse state -----
        self.is_pulsing = False
        self.pulse_end_time = None

        # ----- Latest frame -----
        self.latest_frame = None
        self.frame_count = 0
        self.loop_count = 0

        # ----- ROS interfaces -----
        self.get_logger().info(f'[INIT] Subscribing to camera: {camera_topic}')
        self.create_subscription(Image, camera_topic, self._on_image, 10)
        self.pulse_pub = self.create_publisher(String, '/cart/pulse_cmd', 10)
        self.create_timer(1.0 / control_rate, self._control_loop)

        self.get_logger().info('=' * 50)
        self.get_logger().info('  Steering Controller READY')
        self.get_logger().info('=' * 50)
        self.get_logger().info(f'  Camera:       {camera_topic}')
        self.get_logger().info(f'  Deadband:     {self.deadband}')
        self.get_logger().info(f'  Pulse range:  {self.min_pulse_ms}ms – {self.max_pulse_ms}ms')
        self.get_logger().info(f'  Full lock:    {self.full_lock_ms}ms from center')
        self.get_logger().info(f'  ROI bottom:   {self.roi_bottom_pct}%')
        self.get_logger().info(f'  Control rate: {control_rate} Hz')
        self.get_logger().info(f'  Display:      {self.show_display}')
        self.get_logger().info('=' * 50)
        self.get_logger().warn('Waiting for first camera frame...')

    # -----------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------

    def _on_image(self, msg):
        try:
            self.latest_frame = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frame_count += 1
            if self.frame_count == 1:
                h, w = self.latest_frame.shape[:2]
                self.get_logger().info(
                    f'[CAMERA] First frame received! Size: {w}x{h}, '
                    f'encoding: {msg.encoding}')
            elif self.frame_count % 100 == 0:
                self.get_logger().debug(
                    f'[CAMERA] Frames received: {self.frame_count}')
        except Exception as e:
            self.get_logger().error(f'[CAMERA] Image conversion FAILED: {e}')

    # -----------------------------------------------------------------
    # Main control loop
    # -----------------------------------------------------------------

    def _control_loop(self):
        self.loop_count += 1

        # Wait for current pulse to finish
        if self.is_pulsing:
            now = self.get_clock().now()
            if now >= self.pulse_end_time:
                self.is_pulsing = False
                self.get_logger().debug('[LOOP] Pulse completed, resuming control')
            else:
                remaining_ms = (self.pulse_end_time - now).nanoseconds / 1_000_000
                if self.loop_count % 20 == 0:
                    self.get_logger().debug(
                        f'[LOOP] Waiting for pulse to finish ({remaining_ms:.0f}ms remaining)')
                return

        frame = self.latest_frame
        if frame is None:
            if self.loop_count % 50 == 0:
                self.get_logger().warn(
                    f'[LOOP] No frame available yet (loop #{self.loop_count}, '
                    f'frames received: {self.frame_count})')
            return

        # --- Run segmentation ---
        self.get_logger().debug('[SEG] Running segmentation...')
        mask = self.segmentor.get_mask(frame)
        if mask is None:
            self.get_logger().warn('[SEG] No road detected in frame — YOLO returned no masks')
            return

        h, w = mask.shape
        road_pixels = int(np.sum(mask))
        self.get_logger().debug(
            f'[SEG] Mask obtained: {w}x{h}, road pixels: {road_pixels}')

        # --- ROI: bottom portion of image ---
        roi_start = int(h * (1.0 - self.roi_bottom_pct / 100.0))
        roi = mask[roi_start:, :]
        roi_road_pixels = int(np.sum(roi))

        # --- Find road center via moments ---
        moments = cv2.moments(roi.astype(np.float32))
        if moments['m00'] < 100:
            self.get_logger().warn(
                f'[ROI] Insufficient road pixels in ROI: m00={moments["m00"]:.0f}, '
                f'roi_pixels={roi_road_pixels}, roi_rows={roi_start}:{h}')
            return

        road_center_x = moments['m10'] / moments['m00']
        image_center_x = w / 2.0

        # Normalized error: positive = road is to the right
        error = (road_center_x - image_center_x) / (w / 2.0)

        self.get_logger().debug(
            f'[ERROR] road_cx={road_center_x:.1f}, img_cx={image_center_x:.1f}, '
            f'error={error:+.4f} (deadband={self.deadband})')

        # --- Visualization ---
        if self.show_display:
            self._visualize(frame, mask, roi_start, road_center_x, image_center_x, error)

        # --- Determine pulse ---
        direction = None
        pulse_ms = 0

        if abs(error) > self.deadband:
            # ====== CORRECTION MODE ======
            # Error positive → road center is right → steer RIGHT
            direction = "RIGHT" if error > 0 else "LEFT"

            # Linear mapping: |error| in [deadband, 1.0] → [min_pulse, max_pulse]
            norm_error = (abs(error) - self.deadband) / (1.0 - self.deadband)
            norm_error = min(norm_error, 1.0)
            pulse_ms = int(self.min_pulse_ms + norm_error * (self.max_pulse_ms - self.min_pulse_ms))

            # Clamp to physical limits (don't overshoot full lock)
            if direction == "LEFT":
                max_available = self.full_lock_ms + self.wheel_position_ms
                pulse_ms = min(pulse_ms, int(max_available))
                self.get_logger().debug(
                    f'[PULSE] CORRECTION LEFT: norm_err={norm_error:.3f}, '
                    f'raw_pulse={pulse_ms}ms, max_avail={max_available:.0f}ms')
            else:
                max_available = self.full_lock_ms - self.wheel_position_ms
                pulse_ms = min(pulse_ms, int(max_available))
                self.get_logger().debug(
                    f'[PULSE] CORRECTION RIGHT: norm_err={norm_error:.3f}, '
                    f'raw_pulse={pulse_ms}ms, max_avail={max_available:.0f}ms')

            pulse_ms = max(pulse_ms, self.min_pulse_ms)

        else:
            # ====== DEADBAND MODE: re-center the wheel ======
            self.get_logger().debug(
                f'[DEADBAND] error={error:+.4f}, wheel_pos={self.wheel_position_ms:+.0f}ms')

            if abs(self.wheel_position_ms) >= self.min_pulse_ms:
                # Wheel is off-center → pulse back toward center
                direction = "LEFT" if self.wheel_position_ms > 0 else "RIGHT"
                # Gentle centering: use up to |tally| but cap to avoid overshoot
                pulse_ms = min(int(abs(self.wheel_position_ms)), 500)
                pulse_ms = max(pulse_ms, self.min_pulse_ms)
                self.get_logger().debug(
                    f'[DEADBAND] Centering: pulse {direction} {pulse_ms}ms')
            else:
                # Wheel is approximately centered, nothing to do
                self.wheel_position_ms = 0.0
                self.get_logger().debug('[DEADBAND] Wheel centered, no action needed')
                return

        if direction is None:
            self.get_logger().debug('[PULSE] No direction determined, skipping')
            return

        # --- Update tally ---
        old_pos = self.wheel_position_ms
        if direction == "LEFT":
            self.wheel_position_ms -= pulse_ms
        else:
            self.wheel_position_ms += pulse_ms

        self.wheel_position_ms = max(-self.full_lock_ms,
                                     min(self.full_lock_ms, self.wheel_position_ms))

        # --- Publish pulse command ---
        msg = String()
        msg.data = f"{direction}:{pulse_ms}"
        self.pulse_pub.publish(msg)

        self.get_logger().info(
            f'[PUBLISH] {msg.data} | Error: {error:+.3f} | '
            f'Wheel: {old_pos:+.0f}ms → {self.wheel_position_ms:+.0f}ms')

        # --- Mark as pulsing ---
        self.is_pulsing = True
        self.pulse_end_time = self.get_clock().now() + rclpy.duration.Duration(
            nanoseconds=pulse_ms * 1_000_000)

    # -----------------------------------------------------------------
    # Visualization
    # -----------------------------------------------------------------

    def _visualize(self, frame, mask, roi_start, road_cx, image_cx, error):
        vis = frame.copy()

        # Semi-transparent green road overlay
        mask_colored = np.zeros_like(vis)
        mask_colored[:, :, 1] = mask * 128
        vis = cv2.addWeighted(vis, 1.0, mask_colored, 0.4, 0)

        h, w = vis.shape[:2]

        # ROI boundary
        cv2.line(vis, (0, roi_start), (w, roi_start), (255, 255, 0), 1)

        # Image center (red) vs road center (green)
        cv2.line(vis, (int(image_cx), roi_start), (int(image_cx), h), (0, 0, 255), 2)
        cv2.line(vis, (int(road_cx), roi_start), (int(road_cx), h), (0, 255, 0), 2)

        # Info overlay
        cv2.putText(vis, f'Error: {error:+.3f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(vis, f'Wheel: {self.wheel_position_ms:+.0f}ms', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        mode = "DEADBAND" if abs(error) <= self.deadband else "CORRECTING"
        cv2.putText(vis, f'Mode: {mode}', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        pulsing_str = "PULSING" if self.is_pulsing else "IDLE"
        cv2.putText(vis, f'State: {pulsing_str}', (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 50), 2)

        cv2.putText(vis, f'Frames: {self.frame_count}', (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow('Steering Controller', vis)
        cv2.waitKey(1)


# =============================================================================
# Main
# =============================================================================

def main(args=None):
    rclpy.init(args=args)
    node = SteeringController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
