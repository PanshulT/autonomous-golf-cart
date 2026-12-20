    #!/usr/bin/env python3
import cv2
import numpy as np
import time
import serial
import sys

def build_command(steering):
    # Sends NO throttle (B50 is stop), modifying only the steering (D) parameter.
    return f"*A0B50C0D{steering}E0F0G0H0I0J0#"

def draw_hud(vis, text, color):
    vis.fill(0)
    cv2.rectangle(vis, (50, 50), (550, 250), color, -1)
    cv2.putText(vis, text, (80, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    cv2.imshow('PWM Simple', vis)
    cv2.waitKey(1)

def main():
    print("Starting Simple Steer Sequence...")
    try:
        ser = serial.Serial('/dev/ttyUSB0', 9600, timeout=0.05)
        print("Serial port opened successfully.")
    except Exception as e:
        ser = None
        print(f"Serial port failed: {e}")
        print("Running in visualization-only mode!")

    cv2.namedWindow('PWM Simple', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('PWM Simple', 600, 300)
    vis = np.zeros((300, 600, 3), dtype=np.uint8)
    
    draw_hud(vis, "WAITING FOR INPUT...", (100, 100, 100))

    try:
        while True:
            user_input = input("\nEnter X in seconds (or 'q' to quit): ").strip()
            if user_input.lower() == 'q':
                break
                
            try:
                x = float(user_input)
            except ValueError:
                print("Please enter a valid number.")
                continue
                
            half_x = x / 2.0
            print(f"Executing: RIGHT for {half_x:.2f}s, then LEFT for {half_x:.2f}s")
            
            # --- RIGHT ---
            if ser: ser.write(build_command(51).encode())
            draw_hud(vis, f"RIGHT (51) [{half_x:.2f}s]", (0, 255, 255))  # Cyan
            
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < half_x:
                if cv2.waitKey(1) == 27: return
                
            # --- LEFT ---
            if ser: ser.write(build_command(49).encode())
            draw_hud(vis, f"LEFT (49)  [{half_x:.2f}s]", (255, 255, 0))   # Yellow
            
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < half_x:
                if cv2.waitKey(1) == 27: return

            # --- STOP ---
            if ser: ser.write(build_command(50).encode())
            draw_hud(vis, "STOP (50) & DONE", (50, 50, 50))
            
            # small delay before prompting again
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.5:
                if cv2.waitKey(1) == 27: return

    finally:
        if ser:
            ser.write(build_command(50).encode())
            ser.close()
            print("Serial port closed safely.")
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
