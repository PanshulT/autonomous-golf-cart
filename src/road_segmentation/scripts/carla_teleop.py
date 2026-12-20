#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from carla_msgs.msg import CarlaEgoVehicleControl
import sys
import select
import termios
import tty

MSG = """
Control Your CARLA Vehicle!
---------------------------
Moving around:
        W
   A    S    D

W : Increase Throttle
S : Increase Brake
A : Steer Left
D : Steer Right

X : Emergency Stop / Reset to Zero
Q : Toggle Reverse Gear
SPACE : Toggle Handbrake

CTRL-C to quit
"""

class CarlaTeleop(Node):
    def __init__(self):
        super().__init__('carla_teleop')
        self.declare_parameter('role_name', 'hero')
        role_name = self.get_parameter('role_name').value
        
        self.publisher_ = self.create_publisher(
            CarlaEgoVehicleControl, 
            f'/carla/{role_name}/vehicle_control_cmd', 
            10)
        
        self.timer = self.create_timer(0.05, self.publish_control) # 20 Hz
        
        self.control = CarlaEgoVehicleControl()
        self.control.throttle = 0.0
        self.control.steer = 0.0
        self.control.brake = 0.0
        self.control.hand_brake = False
        self.control.reverse = False
        self.control.gear = 1
        self.control.manual_gear_shift = False

        self.throttle_step = 0.1
        self.steer_step = 0.1
        self.brake_step = 0.2
        
    def publish_control(self):
        self.publisher_.publish(self.control)

def get_key(settings):
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
    if rlist:
        key = sys.stdin.read(1)
    else:
        key = ''
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def main(args=None):
    from rclpy.executors import MultiThreadedExecutor
    import threading

    settings = termios.tcgetattr(sys.stdin)
    
    rclpy.init(args=args)
    teleop_node = CarlaTeleop()

    print(MSG)

    def spin_thread():
        rclpy.spin(teleop_node)

    t = threading.Thread(target=spin_thread, daemon=True)
    t.start()

    try:
        while True:
            key = get_key(settings)
            
            if key == '\x03': # CTRL-C
                break
                
            updated = False
            
            if key == 'w' or key == 'W':
                teleop_node.control.throttle = min(1.0, teleop_node.control.throttle + teleop_node.throttle_step)
                teleop_node.control.brake = 0.0
                updated = True
            elif key == 's' or key == 'S':
                teleop_node.control.brake = min(1.0, teleop_node.control.brake + teleop_node.brake_step)
                teleop_node.control.throttle = 0.0
                updated = True
            elif key == 'a' or key == 'A':
                teleop_node.control.steer = max(-1.0, teleop_node.control.steer - teleop_node.steer_step)
                updated = True
            elif key == 'd' or key == 'D':
                teleop_node.control.steer = min(1.0, teleop_node.control.steer + teleop_node.steer_step)
                updated = True
            elif key == 'q' or key == 'Q':
                teleop_node.control.reverse = not teleop_node.control.reverse
                teleop_node.control.gear = -1 if teleop_node.control.reverse else 1
                updated = True
            elif key == ' ':
                teleop_node.control.hand_brake = not teleop_node.control.hand_brake
                updated = True
            elif key == 'x' or key == 'X':
                teleop_node.control.throttle = 0.0
                teleop_node.control.steer = 0.0
                teleop_node.control.brake = 1.0
                updated = True

            if updated:
                # Print current status overlaying the same line
                sys.stdout.write(f"\rThrottle: {teleop_node.control.throttle:.1f} | Steer: {teleop_node.control.steer:.1f} | Brake: {teleop_node.control.brake:.1f} | Reverse: {teleop_node.control.reverse} | Handbrake: {teleop_node.control.hand_brake}   ")
                sys.stdout.flush()

    except Exception as e:
        print(e)
    finally:
        teleop_node.control.throttle = 0.0
        teleop_node.control.steer = 0.0
        teleop_node.control.brake = 1.0
        teleop_node.control.hand_brake = True
        teleop_node.publish_control()
        
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        teleop_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
