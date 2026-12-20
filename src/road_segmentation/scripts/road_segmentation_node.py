#!/usr/bin/env python3
"""
Road Segmentation Node
Segments road using a YOLO11 segmentation model.

Modes:
  - LIVE (default): subscribes to Intel RealSense camera topic and segments
    each frame in real-time.
  - IMAGE: if 'image_path' parameter is set, processes a single image and
    shuts down.
"""

from ament_index_python.packages import get_package_share_directory
import os
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class RoadSegmentationNode(Node):
    def __init__(self):
        super().__init__('road_segmentation_node')

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter('model_path',
                               os.path.expanduser(os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt'))))
        self.declare_parameter('image_path', '')          # empty = live mode
        self.declare_parameter('confidence', 0.85)
        self.declare_parameter('save_output', True)       # only used in image mode
        self.declare_parameter('output_path', '')         # only used in image mode
        self.declare_parameter('camera_topic',
                               '/carla/hero/rgb/image')
        self.declare_parameter('show_display', True)      # show OpenCV window

        self.model_path = self.get_parameter('model_path').value
        self.image_path = self.get_parameter('image_path').value
        self.conf_thresh = float(self.get_parameter('confidence').value)
        self.save_output = self.get_parameter('save_output').value
        self.output_path = self.get_parameter('output_path').value
        self.camera_topic = self.get_parameter('camera_topic').value
        self.show_display = self.get_parameter('show_display').value

        self.bridge = CvBridge()

        # ── Publishers ──────────────────────────────────────────────
        self.pub_result = self.create_publisher(Image, 'road_segmentation/result_image', 10)
        self.pub_mask = self.create_publisher(Image, 'road_segmentation/road_mask', 10)

        # ── Load YOLO model ─────────────────────────────────────────
        try:
            from ultralytics import YOLO
            self.get_logger().info(f'Loading YOLO model: {self.model_path}')
            self.model = YOLO(self.model_path)
            self.get_logger().info('Model loaded successfully.')
        except ImportError:
            self.get_logger().error(
                'ultralytics is not installed. Run: pip install ultralytics')
            rclpy.shutdown()
            return
        except Exception as e:
            self.get_logger().error(f'Failed to load YOLO model: {e}')
            rclpy.shutdown()
            return

        # ── Decide mode ─────────────────────────────────────────────
        if self.image_path:
            self.get_logger().info(f'IMAGE MODE — will segment: {self.image_path}')
            self.create_timer(0.1, self._run_image_mode)
            self._image_done = False
        else:
            self.get_logger().info(
                f'LIVE MODE — subscribing to: {self.camera_topic}')
            self.subscription = self.create_subscription(
                Image,
                self.camera_topic,
                self._camera_callback,
                10
            )
            self.get_logger().info('Waiting for camera frames…')

    # ================================================================
    #  SHARED: segmentation logic
    # ================================================================

    def _segment(self, img):
        """Run YOLO segmentation on a BGR image.

        Returns:
            overlay  – original image with green road overlay and confidence text
            road_mask – uint8 binary mask (0 / 255)
        """
        results = self.model.predict(img, conf=self.conf_thresh, verbose=False)[0]

        h, w = img.shape[:2]
        road_mask = np.zeros((h, w), dtype=np.uint8)
        overlay = img.copy()

        # Debug: print all available info from results
        self.get_logger().info(f"YOLO Results: boxes={len(results.boxes) if hasattr(results, 'boxes') else 'N/A'}, masks={results.masks.data.shape[0] if results.masks is not None else 0}")

        confidences = []
        if results.masks is not None:
            for idx, mask_tensor in enumerate(results.masks.data):
                mask = mask_tensor.cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

                road_mask = cv2.bitwise_or(road_mask, mask * 255)

                coloured = np.zeros_like(overlay)
                coloured[mask == 1] = (0, 200, 100)
                overlay = cv2.addWeighted(overlay, 1.0, coloured, 0.45, 0)

                # Get confidence for this mask if available
                conf = None
                if hasattr(results, "probs") and results.probs is not None:
                    conf = float(results.probs[idx])
                elif hasattr(results, "boxes") and results.boxes is not None and hasattr(results.boxes, "conf"):
                    # Sometimes confidence is in boxes.conf
                    if idx < len(results.boxes.conf):
                        conf = float(results.boxes.conf[idx])
                if conf is not None:
                    confidences.append(conf)
                    # Overlay confidence on the mask (center of mask)
                    ys, xs = np.where(mask == 1)
                    if len(xs) > 0 and len(ys) > 0:
                        cx, cy = int(np.mean(xs)), int(np.mean(ys))
                        cv2.putText(
                            overlay,
                            f"{conf:.2f}",
                            (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    self.get_logger().info(f"Mask {idx}: confidence={conf:.3f}, center=({cx},{cy}), area={np.sum(mask)}")
                else:
                    self.get_logger().info(f"Mask {idx}: confidence=N/A, area={np.sum(mask)}")
        else:
            self.get_logger().info("No masks found.")

        # Optionally, show average confidence on the image
        if confidences:
            avg_conf = sum(confidences) / len(confidences)
            cv2.putText(
                overlay,
                f"Avg conf: {avg_conf:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )
            self.get_logger().info(f"Average confidence: {avg_conf:.3f}")

        return overlay, road_mask

    # ================================================================
    #  LIVE MODE — camera callback
    # ================================================================
    def _camera_callback(self, msg):
        """Called for every frame from the RealSense camera."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'CV Bridge error: {e}')
            return

        overlay, road_mask = self._segment(cv_image)

        # Publish
        result_msg = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
        result_msg.header = msg.header
        self.pub_result.publish(result_msg)

        mask_msg = self.bridge.cv2_to_imgmsg(road_mask, encoding='mono8')
        mask_msg.header = msg.header
        self.pub_mask.publish(mask_msg)

        # Optional display
        if self.show_display:
            cv2.imshow('Road Segmentation — Overlay', overlay)
            cv2.imshow('Road Segmentation — Mask', road_mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.get_logger().info('User pressed q — shutting down.')
                cv2.destroyAllWindows()
                rclpy.shutdown()

    # ================================================================
    #  IMAGE MODE — one-shot
    # ================================================================
    def _run_image_mode(self):
        """Process a single image and shut down."""
        if self._image_done:
            return
        self._image_done = True

        img = cv2.imread(self.image_path)
        if img is None:
            self.get_logger().error(f'Cannot read image: {self.image_path}')
            rclpy.shutdown()
            return

        self.get_logger().info(
            f'Running segmentation on: {self.image_path}  '
            f'(shape={img.shape}, conf={self.conf_thresh})')

        overlay, road_mask = self._segment(img)

        # Publish
        self.pub_result.publish(self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8'))
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(road_mask, encoding='mono8'))
        self.get_logger().info('Published result_image and road_mask topics.')

        # Save
        if self.save_output:
            if not self.output_path:
                base, ext = os.path.splitext(self.image_path)
                self.output_path = f'{base}_segmented{ext}'
            cv2.imwrite(self.output_path, overlay)
            self.get_logger().info(f'Saved overlay to: {self.output_path}')

            mask_path = os.path.splitext(self.output_path)[0] + '_mask.png'
            cv2.imwrite(mask_path, road_mask)
            self.get_logger().info(f'Saved mask to: {mask_path}')

        # Display
        if self.show_display:
            self.get_logger().info('Displaying result — press any key to close.')
            cv2.imshow('Road Segmentation — Overlay', overlay)
            cv2.imshow('Road Segmentation — Mask', road_mask)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        self.get_logger().info('Done. Shutting down.')
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = RoadSegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
