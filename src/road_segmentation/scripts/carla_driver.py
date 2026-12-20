#!/usr/bin/env python3
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import os
from ultralytics import YOLO
from carla_msgs.msg import CarlaEgoVehicleControl
from std_msgs.msg import Header
from builtin_interfaces.msg import Time

# IMPORTANT FIX: Import the sensor data QoS profile
from rclpy.qos import qos_profile_sensor_data

class RoadBinaryMasker:
    def __init__(self, model_path=None, conf_thresh=0.85):
        model_path = model_path or os.environ.get('ROAD_SEG_MODEL', os.path.join(get_package_share_directory('road_segmentation'), 'models', 'yolo11m-road-seg.pt'))
        self.model_path = os.path.expanduser(model_path)
        self.model = YOLO(self.model_path)
        self.conf_thresh = conf_thresh

    def get_mask(self, image):
        results = self.model.predict(image, conf=self.conf_thresh, verbose=False)[0]
        
        h, w = image.shape[:2]
        road_mask = np.zeros((h, w), dtype=np.uint8)
        
        if results.masks is not None:
            for mask_tensor in results.masks.data:
                mask = mask_tensor.cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                road_mask = cv2.bitwise_or(road_mask, mask)
            
            return road_mask
        else:
            return None

class SteeringAngleCalculator:
    def __init__(self, img_width, img_height, clip_range=(20, 60)):
        self.img_width = img_width
        self.img_height = img_height
        self.clip_range = clip_range

    def calculate_steering_angle(self, road_mask, debug=False):
        clip_start = int(self.img_height * (self.clip_range[0] / 100))
        clip_end = int(self.img_height * (self.clip_range[1] / 100))
        clipped_mask = road_mask[clip_start:clip_end, :]

        edges = cv2.Canny((clipped_mask * 255).astype(np.uint8), 50, 150)
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50, minLineLength=50, maxLineGap=10)

        visualization_img = cv2.cvtColor((road_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        if lines is None:
            return 0.0, visualization_img

        left_lines = []
        right_lines = []

        for line in lines:
            for x1, y1, x2, y2 in line:
                y1 += clip_start
                y2 += clip_start
                slope = (y2 - y1) / (x2 - x1 + 1e-6)
                if slope < 0 and x1 < self.img_width // 2:
                    left_lines.append((x1, y1, x2, y2))
                    cv2.line(visualization_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                elif slope > 0 and x2 > self.img_width // 2:
                    right_lines.append((x1, y1, x2, y2))
                    cv2.line(visualization_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if not left_lines and not right_lines:
            return 0.0, visualization_img

        def average_slope_intercept(lines):
            x_coords, y_coords = [], []
            for x1, y1, x2, y2 in lines:
                x_coords.extend([x1, x2])
                y_coords.extend([y1, y2])
            poly = np.polyfit(x_coords, y_coords, 1)
            slope = poly[0]
            intercept = poly[1]
            return slope, intercept

        left_slope, left_intercept = average_slope_intercept(left_lines) if left_lines else (None, None)
        right_slope, right_intercept = average_slope_intercept(right_lines) if right_lines else (None, None)

        if left_slope is not None and right_slope is not None:
            intersection_x = (right_intercept - left_intercept) / (left_slope - right_slope)
            intersection_y = left_slope * intersection_x + left_intercept
        elif left_slope is not None:
            intersection_x = self.img_width
            intersection_y = left_slope * intersection_x + left_intercept
        elif right_slope is not None:
            intersection_x = 0
            intersection_y = right_slope * intersection_x + right_intercept
        else:
            return 0.0, visualization_img

        intersection_point = (int(intersection_x), int(intersection_y))
        cv2.circle(visualization_img, intersection_point, 5, (255, 0, 0), -1)

        vehicle_mid_x = self.img_width // 2
        vehicle_mid_y = self.img_height
        delta_x = intersection_x - vehicle_mid_x
        delta_y = vehicle_mid_y - intersection_y

        if delta_y == 0:
            return 0.0, visualization_img

        steering_angle = np.arctan(delta_x / delta_y) * 180 / np.pi

        cv2.line(visualization_img, (vehicle_mid_x, vehicle_mid_y), intersection_point, (255, 255, 0), 2)
        return steering_angle, visualization_img

class CarlaDriver(Node):
    def __init__(self):
        super().__init__('carla_driver')
        self.bridge = CvBridge()
        
        # Add startup logs
        self.get_logger().info("Initializing YOLO model... This may take a moment.")
        self.masker = RoadBinaryMasker()
        self.calculator = None
        self.get_logger().info("YOLO model loaded successfully.")

        # IMPORTANT FIX: Use qos_profile_sensor_data instead of a simple queue size of 10
        self.subscription = self.create_subscription(
            Image,
            '/carla/hero/rgb/image',
            self.image_callback,
            qos_profile_sensor_data
        )

        # Create a publisher for CarlaEgoVehicleControl commands
        self.control_pub = self.create_publisher(CarlaEgoVehicleControl, '/carla/hero/vehicle_control_cmd', 10)
        self.get_logger().info("CarlaDriver is fully initialized and waiting for images on /carla/hero/rgb/image...")

    def image_callback(self, msg):
        try:
            # Let us know the first time an image successfully arrives
            self.get_logger().info("Image received from CARLA!", once=True)
            
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            height, width, _ = cv_image.shape

            if self.calculator is None:
                self.calculator = SteeringAngleCalculator(width, height, clip_range=(0, 70))

            # Get the road mask
            road_mask = self.masker.get_mask(cv_image)
            if road_mask is None:
                self.get_logger().warn("No road detected in the image.")
                return

            # Calculate steering angle and get visualization
            steering_angle, visualization = self.calculator.calculate_steering_angle(road_mask, debug=True)
            self.get_logger().info(f"Calculated Steering Angle: {steering_angle:.2f} degrees")

            # Overlay the steering angle on the visualization image
            text = f"Steering Angle: {steering_angle:.2f} degrees"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            font_color = (0, 255, 0)  # Green color in BGR
            font_thickness = 2
            text_position = (10, 30)  # Top-left corner

            cv2.putText(visualization, text, text_position, font, font_scale, font_color, font_thickness)

            # Display the visualization
            cv2.imshow('CARLA RGB Front Camera with Steering Lines', visualization)
            cv2.waitKey(1)

            # Publish control commands
            self.publish_control_commands(steering_angle)

        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def publish_control_commands(self, steering_angle):
        # Deadband threshold (in degrees)
        deadband_threshold = 2.0  # Adjust this value as needed

        # Maximum steering angle (in degrees)
        max_steering_angle = 20.0  # Adjust this value as needed

        # Base steering sensitivity factor
        base_sensitivity = 0.98  # Adjust this value as needed

        # Speed-dependent steering sensitivity
        target_speed_kmh = 10.0
        target_speed_ms = target_speed_kmh * (1000.0 / 3600.0)
        speed_factor = np.clip(target_speed_ms / 10.0, 0.5, 1.0)  # Adjust the divisor as needed
        steering_sensitivity = base_sensitivity * speed_factor

        # Apply deadband to the steering angle
        if abs(steering_angle) < deadband_threshold:
            steering_angle = 0.0  # No steering correction within the deadband

        # Limit the steering angle to the maximum value
        steering_angle = np.clip(steering_angle, -max_steering_angle, max_steering_angle)

        # Reduce steering sensitivity
        steering_angle *= steering_sensitivity

        # Dynamic throttle control
        min_throttle = 0.2  # Minimum throttle value
        max_throttle = 0.5  # Maximum throttle value

        # Calculate throttle scaling factor based on steering angle
        steering_abs = abs(steering_angle)
        throttle_scaling = 1.0 - (steering_abs / max_steering_angle)  # Scale throttle inversely with steering angle
        throttle = min_throttle + (max_throttle - min_throttle) * throttle_scaling

        # Create a CarlaEgoVehicleControl message for vehicle control
        control_msg = CarlaEgoVehicleControl()

        # Set the header
        control_msg.header = Header()
        control_msg.header.stamp = self.get_clock().now().to_msg()
        control_msg.header.frame_id = 'base_link'

        # Set the throttle (speed control)
        control_msg.throttle = float(np.clip(throttle, min_throttle, max_throttle))  # Ensure throttle stays within bounds

        # Set the steering angle (converted to a value between -1.0 and 1.0)
        control_msg.steer = float(np.clip(np.radians(steering_angle) / 1.22, -1.0, 1.0))

        # Set other fields
        control_msg.brake = 0.0  # No braking
        control_msg.hand_brake = False  # Hand brake disabled
        control_msg.reverse = False  # Not in reverse
        control_msg.gear = 1  # First gear
        control_msg.manual_gear_shift = False  # Automatic gear shifting

        # Publish the control message
        self.control_pub.publish(control_msg)

def main(args=None):
    rclpy.init(args=args)
    carla_driver = CarlaDriver()
    try:
        rclpy.spin(carla_driver)
    except KeyboardInterrupt:
        carla_driver.get_logger().info("Shutting down cleanly...")
    finally:
        carla_driver.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()