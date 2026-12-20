#!/usr/bin/env python3
"""
Drive Bridge Node
=================
Middle bridge between the steering controller and the serial port / CARLA.

Subscribes to pulse commands from the steering controller, converts them
to serial command strings using the cart's protocol, and publishes those
strings to a ROS2 topic.

Architecture:
  /cart/pulse_cmd -> [DriveBridge] -> /cart/serial_cmd  (String)
                                  -> serial port       (commented out)

Serial protocol (from drivebywire.py):
  *A{a}B{throttle}C{c}D{steering}E{li}F{horn}G{light}H{ri}I{brake}J{reverse}#
  Steering: 0 = full left, 50 = stop, 100 = full right
  Throttle: 50 = neutral, >50 = forward
"""

import sys
import traceback

print('[drive_bridge] Script starting...', flush=True)

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    print('[drive_bridge] All imports OK', flush=True)
except ImportError as e:
    print(f'[drive_bridge] IMPORT ERROR: {e}', flush=True)
    traceback.print_exc()
    sys.exit(1)


# =============================================================================
# Serial Protocol
# =============================================================================

def build_serial_command(
    a_val=0,
    b_throttle=50,
    c_val=0,
    d_steering=50,
    e_left_indicator=0,
    f_horn=0,
    g_light=0,
    h_right_indicator=0,
    i_brake=0,
    j_reverse=0
):
    """Build the cart's serial command string."""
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


# =============================================================================
# Drive Bridge Node
# =============================================================================

class DriveBridge(Node):
    """
    Receives pulse commands (direction + duration_ms) from the steering
    controller and converts them to serial command strings at a fixed rate.

    During a pulse, the steering field is set to full left (D=0) or
    full right (D=100). When the pulse expires, steering returns to
    stop (D=50). Throttle is held constant for steady forward motion.
    """

    def __init__(self):
        super().__init__('drive_bridge')

        self.get_logger().info('[INIT] Drive Bridge initializing...')

        # ----- Parameters -----
        self.declare_parameter('throttle_value', 55)       # 50=neutral, >50=forward
        self.declare_parameter('serial_port', '/dev/ttyUSB1')
        self.declare_parameter('serial_enabled', False)    # Disabled for simulation
        self.declare_parameter('command_rate_hz', 20.0)

        self.throttle = self.get_parameter('throttle_value').value
        self.serial_port_name = self.get_parameter('serial_port').value
        self.serial_enabled = self.get_parameter('serial_enabled').value
        rate_hz = self.get_parameter('command_rate_hz').value

        # ----- Steering state -----
        self.steering_cmd = 50   # 50 = stop turning

        # ----- Pulse state -----
        self.pulse_active = False
        self.pulse_end_time = None
        self.pulse_count = 0
        self.cmd_count = 0

        # ----- Serial port (commented out for simulation) -----
        # if self.serial_enabled:
        #     import serial
        #     self.ser = serial.Serial(
        #         port=self.serial_port_name,
        #         baudrate=9600,
        #         bytesize=serial.EIGHTBITS,
        #         parity=serial.PARITY_NONE,
        #         stopbits=serial.STOPBITS_ONE,
        #         timeout=0.05
        #     )
        #     self.get_logger().info(f'[INIT] Serial port {self.serial_port_name} opened')

        # ----- ROS interfaces -----
        self.get_logger().info('[INIT] Creating subscription to /cart/pulse_cmd')
        self.create_subscription(String, '/cart/pulse_cmd', self._on_pulse, 10)

        self.get_logger().info('[INIT] Creating publisher on /cart/serial_cmd')
        self.serial_pub = self.create_publisher(String, '/cart/serial_cmd', 10)

        self.get_logger().info(f'[INIT] Creating timer at {rate_hz} Hz')
        self.create_timer(1.0 / rate_hz, self._send_command)

        self.get_logger().info('=' * 50)
        self.get_logger().info('  Drive Bridge READY')
        self.get_logger().info('=' * 50)
        self.get_logger().info(f'  Throttle:      {self.throttle}')
        self.get_logger().info(f'  Command rate:  {rate_hz} Hz')
        self.get_logger().info(f'  Serial port:   {self.serial_port_name}')
        self.get_logger().info(f'  Serial active: {"ENABLED" if self.serial_enabled else "DISABLED (simulation)"}')
        self.get_logger().info('=' * 50)
        self.get_logger().info('Publishing serial commands to /cart/serial_cmd ...')

    # -----------------------------------------------------------------
    # Pulse handler
    # -----------------------------------------------------------------

    def _on_pulse(self, msg):
        """
        Handle pulse command: 'LEFT:150' or 'RIGHT:200'
        Sets steering to full left/right and starts a timer.
        """
        try:
            self.pulse_count += 1
            parts = msg.data.split(':')
            direction = parts[0].upper()
            duration_ms = int(parts[1])

            if direction == 'LEFT':
                self.steering_cmd = 0       # Full left
            elif direction == 'RIGHT':
                self.steering_cmd = 100     # Full right
            else:
                self.get_logger().warn(f'[PULSE] Unknown direction: {direction}')
                return

            self.pulse_active = True
            self.pulse_end_time = self.get_clock().now() + rclpy.duration.Duration(
                nanoseconds=duration_ms * 1_000_000)

            self.get_logger().info(
                f'[PULSE #{self.pulse_count}] Received: {direction} for {duration_ms}ms '
                f'→ steering_cmd={self.steering_cmd}')

        except Exception as e:
            self.get_logger().error(f'[PULSE] Failed to parse "{msg.data}": {e}')

    # -----------------------------------------------------------------
    # Periodic serial command sender
    # -----------------------------------------------------------------

    def _send_command(self):
        """Build and publish/send serial commands at a fixed rate."""
        self.cmd_count += 1

        # Check if pulse has ended
        if self.pulse_active and self.get_clock().now() >= self.pulse_end_time:
            self.get_logger().info(
                f'[SERIAL] Pulse ended, steering back to 50 (stop)')
            self.steering_cmd = 50   # Stop turning
            self.pulse_active = False

        # Build serial command string
        cmd = build_serial_command(
            b_throttle=self.throttle,
            d_steering=self.steering_cmd
        )

        # Publish to ROS topic
        ros_msg = String()
        ros_msg.data = cmd
        self.serial_pub.publish(ros_msg)

        # Log periodically (every 100 commands = every 5s at 20Hz)
        if self.cmd_count % 100 == 0:
            state = "PULSING" if self.pulse_active else "IDLE"
            self.get_logger().info(
                f'[SERIAL] cmd #{self.cmd_count} | state={state} | '
                f'steering={self.steering_cmd} | throttle={self.throttle} | '
                f'pulses_received={self.pulse_count}')
        elif self.cmd_count <= 3:
            # Log first few commands to confirm publishing works
            self.get_logger().info(
                f'[SERIAL] First publish #{self.cmd_count}: {cmd}')

        # Send to serial port (commented out for simulation)
        # if self.serial_enabled:
        #     self.ser.write(cmd.encode())

    # -----------------------------------------------------------------
    # Clean shutdown
    # -----------------------------------------------------------------

    def destroy_node(self):
        """Stop the cart on shutdown."""
        stop_cmd = build_serial_command(b_throttle=50, d_steering=50)

        ros_msg = String()
        ros_msg.data = stop_cmd
        self.serial_pub.publish(ros_msg)

        # if self.serial_enabled:
        #     self.ser.write(stop_cmd.encode())
        #     self.ser.close()

        self.get_logger().info(
            f'[SHUTDOWN] Drive Bridge stopped | '
            f'Total commands sent: {self.cmd_count} | '
            f'Total pulses handled: {self.pulse_count}')
        super().destroy_node()


# =============================================================================
# Main
# =============================================================================

def main(args=None):
    print('[drive_bridge] Initializing rclpy...', flush=True)
    rclpy.init(args=args)
    print('[drive_bridge] Creating DriveBridge node...', flush=True)
    node = DriveBridge()
    try:
        print('[drive_bridge] Spinning...', flush=True)
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('[drive_bridge] Keyboard interrupt', flush=True)
    except Exception as e:
        print(f'[drive_bridge] FATAL ERROR: {e}', flush=True)
        traceback.print_exc()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
