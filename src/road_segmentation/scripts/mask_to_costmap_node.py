#!/usr/bin/env python3
"""
Mask-to-Costmap Converter Node

Subscribes to the road segmentation binary mask and the RealSense depth image,
projects road pixels into 3D using camera intrinsics, and publishes a local
OccupancyGrid suitable for Nav2.

Road pixels → free (0), non-road → occupied (100), unknown → -1.
"""

import numpy as np
import rclpy
from rclpy.node import Node

import message_filters
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge
from builtin_interfaces.msg import Time


class MaskToCostmapNode(Node):
    def __init__(self):
        super().__init__('mask_to_costmap_node')

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter('depth_topic',
                               '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic',
                               '/camera/camera/color/camera_info')
        self.declare_parameter('mask_topic',
                               'road_segmentation/road_mask')
        self.declare_parameter('grid_resolution', 0.05)   # metres per cell
        self.declare_parameter('grid_width', 10.0)        # metres (lateral)
        self.declare_parameter('grid_height', 10.0)       # metres (forward)
        self.declare_parameter('max_depth', 10.0)          # metres
        self.declare_parameter('depth_scale', 0.001)       # RealSense default: mm → m
        self.declare_parameter('sample_step', 4)           # process every Nth pixel
        self.declare_parameter('costmap_frame', 'camera_link')

        self.depth_topic = self.get_parameter('depth_topic').value
        self.camera_info_topic = self.get_parameter('camera_info_topic').value
        self.mask_topic = self.get_parameter('mask_topic').value
        self.resolution = self.get_parameter('grid_resolution').value
        self.grid_width = self.get_parameter('grid_width').value
        self.grid_height = self.get_parameter('grid_height').value
        self.max_depth = self.get_parameter('max_depth').value
        self.depth_scale = self.get_parameter('depth_scale').value
        self.sample_step = self.get_parameter('sample_step').value
        self.costmap_frame = self.get_parameter('costmap_frame').value

        self.bridge = CvBridge()
        self.camera_intrinsics = None  # will be set from CameraInfo

        # Grid dimensions in cells
        self.grid_w = int(self.grid_width / self.resolution)
        self.grid_h = int(self.grid_height / self.resolution)

        # ── Publisher ───────────────────────────────────────────────
        self.pub_costmap = self.create_publisher(
            OccupancyGrid, '/road_segmentation/local_costmap', 10)

        # ── Camera info subscriber (latched, just need it once) ────
        self.cam_info_sub = self.create_subscription(
            CameraInfo, self.camera_info_topic,
            self._camera_info_cb, 10)

        # ── Synchronized mask + depth subscribers ──────────────────
        self.mask_sub = message_filters.Subscriber(self, Image, self.mask_topic)
        self.depth_sub = message_filters.Subscriber(self, Image, self.depth_topic)

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.mask_sub, self.depth_sub], queue_size=10, slop=0.1)
        self.sync.registerCallback(self._synced_cb)

        self.get_logger().info(
            f'Mask-to-Costmap ready. Waiting for mask + depth + camera_info...')
        self.get_logger().info(f'  mask:       {self.mask_topic}')
        self.get_logger().info(f'  depth:      {self.depth_topic}')
        self.get_logger().info(f'  cam_info:   {self.camera_info_topic}')
        self.get_logger().info(
            f'  grid: {self.grid_width}m × {self.grid_height}m @ {self.resolution}m/cell '
            f'({self.grid_w}×{self.grid_h} cells)')

    # ────────────────────────────────────────────────────────────────
    def _camera_info_cb(self, msg: CameraInfo):
        """Extract intrinsics from CameraInfo (only need this once)."""
        if self.camera_intrinsics is not None:
            return

        # K matrix: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.camera_intrinsics = True

        self.get_logger().info(
            f'Camera intrinsics received: fx={self.fx:.1f}, fy={self.fy:.1f}, '
            f'cx={self.cx:.1f}, cy={self.cy:.1f}')

    # ────────────────────────────────────────────────────────────────
    def _synced_cb(self, mask_msg: Image, depth_msg: Image):
        """Process a synchronized mask + depth pair."""
        if self.camera_intrinsics is None:
            self.get_logger().warn('No camera_info yet — skipping frame.',
                                   throttle_duration_sec=2.0)
            return

        # Convert messages to numpy
        try:
            mask = self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding='mono8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'CV Bridge error: {e}')
            return

        # Convert depth to float metres
        depth_f = depth.astype(np.float32)
        if depth_f.max() > 100.0:
            # Depth is likely in mm (uint16), convert to metres
            depth_f *= self.depth_scale

        # ── Get road pixel coordinates (subsampled for speed) ──────
        road_ys, road_xs = np.where(mask[::self.sample_step, ::self.sample_step] > 127)
        road_ys = road_ys * self.sample_step
        road_xs = road_xs * self.sample_step

        if len(road_ys) == 0:
            # No road detected — publish fully occupied grid
            self._publish_grid(None, mask_msg.header.stamp)
            return

        # ── Project to 3D (camera optical frame) ───────────────────
        # In camera optical frame: X=right, Y=down, Z=forward
        z = depth_f[road_ys, road_xs]

        # Filter out invalid depths
        valid = (z > 0.1) & (z < self.max_depth) & np.isfinite(z)
        road_xs = road_xs[valid]
        road_ys = road_ys[valid]
        z = z[valid]

        if len(z) == 0:
            self._publish_grid(None, mask_msg.header.stamp)
            return

        # Back-project: pixel → 3D point
        x_3d = (road_xs.astype(np.float32) - self.cx) * z / self.fx  # lateral
        z_3d = z                                                       # forward

        # ── Build occupancy grid ───────────────────────────────────
        # Grid is centred laterally on the camera, extends forward
        # grid_x_3d: lateral (centered), grid_y_3d: forward
        grid = np.full((self.grid_h, self.grid_w), 100, dtype=np.int8)  # default occupied

        # Map 3D coords → grid cells
        # lateral: center of grid = grid_w/2
        gx = ((x_3d / self.resolution) + self.grid_w / 2).astype(np.int32)
        # forward: z_3d starts at 0 (camera) → row 0 of grid
        gy = (z_3d / self.resolution).astype(np.int32)

        # Clamp to grid bounds
        in_bounds = (gx >= 0) & (gx < self.grid_w) & (gy >= 0) & (gy < self.grid_h)
        gx = gx[in_bounds]
        gy = gy[in_bounds]

        # Mark road cells as free
        grid[gy, gx] = 0

        self._publish_grid(grid, mask_msg.header.stamp)

    # ────────────────────────────────────────────────────────────────
    def _publish_grid(self, grid, stamp):
        """Publish an OccupancyGrid message."""
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = self.costmap_frame

        msg.info.resolution = self.resolution
        msg.info.width = self.grid_w
        msg.info.height = self.grid_h

        # Origin: the grid starts at the camera, centred laterally
        msg.info.origin = Pose()
        msg.info.origin.position.x = 0.0
        msg.info.origin.position.y = -(self.grid_width / 2.0)
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        if grid is None:
            # Fully occupied (no road detected)
            msg.data = [100] * (self.grid_w * self.grid_h)
        else:
            msg.data = grid.flatten().tolist()

        self.pub_costmap.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MaskToCostmapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
