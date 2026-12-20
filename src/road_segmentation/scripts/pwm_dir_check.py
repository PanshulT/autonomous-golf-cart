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
    cv2.imshow('PWM Dir Check', vis)
    cv2.waitKey(1)

def main():
    print("Starting Direction Steer Sequence...")
    try:
        ser = serial.Serial('/dev/ttyUSB0', 9600, timeout=0.05)
        print("Serial port opened successfully.")
    except Exception as e:
        ser = None
        print(f"Serial port failed: {e}")
        print("Running in visualization-only mode!")

    cv2.namedWindow('PWM Dir Check', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('PWM Dir Check', 600, 300)
    vis = np.zeros((300, 600, 3), dtype=np.uint8)
    
    draw_hud(vis, "WAITING FOR INPUT...", (100, 100, 100))

    try:
        while True:
            dir_in = input("\nEnter direction ('r' for Right, 'l' for Left, 'q' to quit): ").strip().lower()
            if dir_in == 'q':
                break
            if dir_in not in ['r', 'l']:
                print("Invalid direction. Use 'r' or 'l'.")
                continue
                
            time_in = input("Enter ON duration in seconds (e.g. 0.2 for 200ms): ").strip()
            if time_in.lower() == 'q':
                break
            try:
                duration = float(time_in)
            except ValueError:
                print("Invalid duration.")
                continue

            stop_in = input("Enter STOP duration in seconds: ").strip()
            if stop_in.lower() == 'q':
                break
            try:
                stop_duration = float(stop_in)
            except ValueError:
                print("Invalid stop duration.")
                continue
                
            print(f"Executing 2x: {dir_in.upper()} ({duration:.3f}s) -> STOP ({stop_duration:.3f}s)")
            
            # --- EXECUTE 2x ---
            if dir_in == 'r':
                steer_cmd = 51
                color = (0, 255, 255) # Cyan
                text_on = f"RIGHT (51) [{duration:.3f}s]"
            else:
                steer_cmd = 49
                color = (255, 255, 0) # Yellow
                text_on = f"LEFT (49)  [{duration:.3f}s]"
                
            for pulse_idx in range(2):
                # ON
                if ser: ser.write(build_command(steer_cmd).encode())
                draw_hud(vis, f"{text_on} (Pulse {pulse_idx+1}/2)", color)
                
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < duration:
                    if cv2.waitKey(1) == 27: return

                # STOP
                if ser: ser.write(build_command(50).encode())
                draw_hud(vis, f"STOP (50) [{stop_duration:.3f}s]", (50, 50, 50))
                
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < stop_duration:
                    if cv2.waitKey(1) == 27: return

            # brief pause before returning to prompt
            draw_hud(vis, "SEQUENCE DONE", (0, 200, 0))
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 0.2:
                if cv2.waitKey(1) == 27: return

    finally:
        if ser:
            ser.write(build_command(50).encode())
            ser.close()
            print("Serial port closed safely.")
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
