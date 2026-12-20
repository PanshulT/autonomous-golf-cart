# Autonomous Golf Cart: Vision-Based Autonomy Stack

End-to-end autonomy for an electric golf cart at BITS Pilani, K. K. Birla Goa Campus. The stack covers **perception, localisation, planning and control** in a modular **ROS 2 (Humble)** architecture. It was validated in the **CARLA** simulator before being deployed on the real vehicle.

Supervisor: Prof. Neena Goveas, Department of Computer Science and Information Systems · Jan–May 2026 · team [BITSAuto](https://github.com/BITSAuto)

![Road segmentation demo: input, drivable-area overlay with road-centre points, binary mask](docs/segmentation_demo.jpg)
*Left to right: camera frame; YOLOv11 drivable-area segmentation, with the red dots marking the road centre in each row of the control region and the white line the image centre; the binary road mask. The offset between the dots and the line is the steering error.*

---

## Architecture

```mermaid
flowchart LR
    RS[Intel RealSense D435i<br/>RGB + depth] --> SEG
    CARLA[CARLA camera] -.sim.-> SEG
    SEG[road_segmentation_node<br/>YOLOv11-seg] -- road_mask --> COST[mask_to_costmap_node]
    RS -- depth --> COST
    COST -- OccupancyGrid --> NAV2[Nav2 local costmap]

    SEG --> CTRL[steering_controller /<br/>rotary_encoder_driver]
    ENC[Rotary encoder<br/>steering angle] --> CTRL
    CTRL -- /cart/pulse_cmd --> DB[drive_bridge]
    DB -- UART @ 20 Hz --> MCU[Drive-by-wire MCU<br/>steer · throttle · brake · indicators]

    LIDAR[Livox MID-360] --> FL[FAST-LIO2<br/>3D SLAM]
    FL -- odometry + point cloud --> NAV2
```

## What's here

| Area | Node / script | What it does |
|---|---|---|
| **Perception** | `road_segmentation_node.py` | YOLOv11-m segmentation of the drivable area. Publishes `road_segmentation/road_mask` (mono8) and an overlay image. Also runs offline on a single image. |
| | `mask_to_costmap_node.py` | Fuses the road mask with RealSense depth, back-projects road pixels using the camera intrinsics, and publishes a local `OccupancyGrid` for Nav2 (road = free, non-road = occupied). |
| | `realsense_publisher.py` | Lightweight D435i RGB publisher. |
| **Control** | `steering_controller.py` | Computes the lateral error between the road centre and the image centre over a bottom region of interest, then maps it to time-based steering pulses. The real cart only supports "full left / full right / stop", so the node tracks the estimated wheel position with a pulse tally. |
| | `rotary_encoder_driver.py` | **Closed-loop lane centring.** A cascade controller: the outer PID turns the vision offset into a target steering angle, and the inner PID tracks that angle against **live rotary-encoder feedback** using software PWM. A speed PI loop sets throttle. |
| | `drive_bridge.py` | ROS 2 bridge that turns high-level pulse commands into the cart's UART protocol (`*A…B{throttle}…D{steering}E…H{indicators}I{brake}J{reverse}#`) at **20 Hz**: steering, throttle, braking and indicators. |
| | `drivebywire.py` | Low-level serial drive-by-wire interface and protocol reference. |
| **Simulation** | `carla_final_driver.py`, `carla_heading.py`, `carla_driver.py`, `carla_game_driver.py`, `carla_teleop.py`, … | CARLA validation of the same perception and control loop with realistic sensor placement and vehicle constraints. Includes a heading HUD comparing IMU heading with the road direction. |
| **Hardware tests** | `pwm_check.py`, `pwm_dir_check.py` | Bench tests for the steering motor and its direction. |
| **Mapping** | FAST-LIO2 (external) | Livox MID-360 LiDAR-inertial odometry and dense mapping through [FAST_LIO_ROS2](https://github.com/Taeyoung96/FAST_LIO_ROS2) with the `mid360` config. |

## Build

```bash
# Ubuntu 22.04 + ROS 2 Humble
pip install ultralytics opencv-python pyserial pyrealsense2
mkdir -p ~/cart_ws/src && cd ~/cart_ws/src
git clone https://github.com/PanshulT/autonomous-golf-cart.git
cd ~/cart_ws && colcon build && source install/setup.bash
```

The trained weights (`models/yolo11m-road-seg.pt`) are installed with the package. Set `ROAD_SEG_MODEL=/path/to/weights.pt` to use a different model.

## Run

```bash
# Lane following in CARLA (start CARLA and carla-ros-bridge first)
ros2 launch road_segmentation lane_following.launch.py sim:=true

# Lane following on the real cart (RealSense + UART drive-by-wire)
ros2 launch road_segmentation lane_following.launch.py sim:=false serial_port:=/dev/ttyUSB0

# Segmentation → costmap for Nav2
ros2 launch road_segmentation segmentation_costmap.launch.py camera_topic:=/camera/camera/color/image_raw

# Segment a single image offline
ros2 run road_segmentation road_segmentation_node.py --ros-args -p image_path:=/path/to/frame.png

# LiDAR SLAM (FAST_LIO_ROS2 workspace)
ros2 launch fast_lio mapping_mid360.launch.py
```

## Notes
- Steering hardware: motor command `49` = turn left, `50` = stop, `51` = turn right, in discrete pulses. This is why the controllers use pulse scheduling and software PWM instead of a continuous steering angle.
- The perception and control nodes are the same in simulation and on the cart. Only the camera topic and `serial_enabled` change.

## Credits
Developed as a project under Prof. Neena Goveas with the BITSAuto team. Later work by the team, such as traversability, the cart driver and the vehicle bridge, lives in the [BITSAuto organisation](https://github.com/BITSAuto).
