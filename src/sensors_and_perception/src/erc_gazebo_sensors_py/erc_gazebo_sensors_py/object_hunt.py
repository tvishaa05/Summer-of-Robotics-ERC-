#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

import cv2
import numpy as np
import threading
import time

from ultralytics import YOLO


# Objects placed in world.sdf and their corresponding YOLO (COCO) class names
SIMULATION_OBJECTS = [
    ("Fire Hydrant",       "fire hydrant"),
    ("Dining Table",       "dining table"),
    ("Bottle / Coke Can",  "bottle"),
    ("Cardboard Box",      "suitcase"),
]

# How close the robot should get before stopping (in meters)
STOP_DISTANCE = 0.7

# How fast the robot moves forward
FORWARD_SPEED = 0.2

# How fast the robot turns
TURN_SPEED = 0.3

# How fast the robot spins when searching
SEARCH_SPIN_SPEED = 0.4


class ObjectHuntNode(Node):

    def __init__(self):
        super().__init__('object_hunt')

        self.model = YOLO("yolov8s.pt")
        self.get_logger().info("YOLO model loaded!")

        self.image_sub = self.create_subscription(
            Image, 'camera/image', self.image_callback, 1)

        self.depth_sub = self.create_subscription(
            Image, 'camera/depth_image', self.depth_callback, 1)

        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)

        self.bridge = CvBridge()

        self.latest_rgb = None
        self.latest_depth = None
        self.frame_lock = threading.Lock()

        self.target_object = None       # YOLO class name to search for
        self.target_display_name = None # Human-readable label for the UI

        self.state = "WAITING"   # WAITING, SEARCHING, TRACKING, DONE

        self.running = True

        self.spin_thread = threading.Thread(target=self.ros_spin, daemon=True)
        self.spin_thread.start()

        self.input_thread = threading.Thread(target=self.ask_for_target, daemon=True)
        self.input_thread.start()

    def ros_spin(self):
        while rclpy.ok() and self.running:
            rclpy.spin_once(self, timeout_sec=0.05)

    def ask_for_target(self):
        print("\n========================================")
        print("       THE GREAT OBJECT HUNT")
        print("========================================")
        print("Objects available in the simulation:\n")
        for i, (display, yolo_name) in enumerate(SIMULATION_OBJECTS, start=1):
            print(f"  {i}. {display}  (detected as: '{yolo_name}')")
        print("\nEnter the number of the object to hunt:")

        while True:
            choice = input("> ").strip()
            if choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(SIMULATION_OBJECTS):
                    self.target_display_name, self.target_object = SIMULATION_OBJECTS[idx]
                    self.state = "SEARCHING"
                    print(f"\nTarget locked: {self.target_display_name}")
                    print("Robot is now searching...\n")
                    return
            print(f"Please enter a number between 1 and {len(SIMULATION_OBJECTS)}.")

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.frame_lock:
            self.latest_rgb = frame

    def depth_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        with self.frame_lock:
            self.latest_depth = depth

    def get_distance_at(self, depth_image, cx, cy):
        h, w = depth_image.shape[:2]
        cx = max(0, min(cx, w - 1))
        cy = max(0, min(cy, h - 1))
        dist = float(depth_image[cy, cx])
        if dist <= 0.0 or not np.isfinite(dist):
            return None
        return dist

    def stop_robot(self):
        msg = Twist()
        self.cmd_vel_pub.publish(msg)

    def spin_robot(self):
        msg = Twist()
        msg.angular.z = SEARCH_SPIN_SPEED
        self.cmd_vel_pub.publish(msg)

    def move_robot(self, linear_x, angular_z):
        msg = Twist()
        msg.linear.x = linear_x
        msg.angular.z = angular_z
        self.cmd_vel_pub.publish(msg)

    def run_detection(self, frame):
        results = self.model(frame, conf=0.35, imgsz=640, verbose=False)

        best_box = None
        best_conf = 0.0

        for result in results:
            for box in result.boxes:
                class_name = self.model.names[int(box.cls[0])].lower()
                confidence = float(box.conf[0])
                if class_name == self.target_object and confidence > best_conf:
                    best_conf = confidence
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    best_box = (x1, y1, x2, y2, class_name, confidence)

        return best_box

    def draw_display(self, frame, target_box, distance, state):
        h, w = frame.shape[:2]

        # Draw all detections lightly
        results = self.model(frame.copy(), conf=0.35, imgsz=640, verbose=False)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

        if target_box is not None:
            x1, y1, x2, y2, name, conf = target_box
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)

            label = f"TARGET: {self.target_display_name} ({conf:.2f})"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if distance is not None:
                cv2.putText(frame, f"Distance: {distance:.2f} m", (x1, y2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 0, 0), 1)

        status_colors = {
            "WAITING":   (200, 200, 0),
            "SEARCHING": (0, 165, 255),
            "TRACKING":  (0, 255, 0),
            "DONE":      (0, 0, 255),
        }
        color = status_colors.get(state, (255, 255, 255))

        target_text = self.target_display_name if self.target_display_name else "none"
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.putText(frame, f"Target: {target_text}  |  State: {state}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return frame

    def display_loop(self):
        cv2.namedWindow("Object Hunt", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("Object Hunt", 1200, 700)

        while rclpy.ok() and self.running:
            with self.frame_lock:
                rgb   = self.latest_rgb.copy()   if self.latest_rgb   is not None else None
                depth = self.latest_depth.copy() if self.latest_depth is not None else None

            if rgb is None:
                time.sleep(0.05)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    self.running = False
                continue

            if self.state == "WAITING":
                frame = rgb.copy()
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
                cv2.putText(frame, "Select a target in the terminal...",
                            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 0), 2)
                cv2.imshow("Object Hunt", frame)

            elif self.state == "SEARCHING":
                self.spin_robot()
                frame = rgb.copy()
                target_box = self.run_detection(frame)
                if target_box is not None:
                    self.state = "TRACKING"
                    self.stop_robot()
                    print(f"Target found: {self.target_display_name}!")
                else:
                    frame = self.draw_display(frame, None, None, "SEARCHING")
                    cv2.imshow("Object Hunt", frame)

            elif self.state == "TRACKING":
                frame = rgb.copy()
                target_box = self.run_detection(frame)

                if target_box is None:
                    self.state = "SEARCHING"
                    self.stop_robot()
                else:
                    x1, y1, x2, y2, name, conf = target_box
                    cx = (x1 + x2) // 2

                    distance = None
                    if depth is not None:
                        cy_center = (y1 + y2) // 2
                        distance = self.get_distance_at(depth, cx, cy_center)

                    if distance is not None:
                        print(f"Tracking {self.target_display_name} | Distance: {distance:.2f} m")

                        if distance <= STOP_DISTANCE:
                            self.state = "DONE"
                            self.stop_robot()
                        else:
                            frame_center = frame.shape[1] // 2
                            error = cx - frame_center
                            if abs(error) > 50:
                                self.move_robot(0.0, -TURN_SPEED if error > 0 else TURN_SPEED)
                            else:
                                self.move_robot(FORWARD_SPEED, 0.0)
                    else:
                        frame_center = frame.shape[1] // 2
                        error = cx - frame_center
                        if abs(error) > 50:
                            self.move_robot(0.0, -TURN_SPEED if error > 0 else TURN_SPEED)
                        else:
                            self.move_robot(FORWARD_SPEED, 0.0)

                    frame = self.draw_display(frame, target_box, distance, "TRACKING")
                    cv2.imshow("Object Hunt", frame)

            elif self.state == "DONE":
                self.stop_robot()
                frame = rgb.copy()
                h, w = frame.shape[:2]

                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 0), -1)
                cv2.putText(frame, "Mission Completed!",
                            (w // 2 - 250, h // 2 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, f"Reached: {self.target_display_name}",
                            (w // 2 - 260, h // 2 + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                cv2.imshow("Object Hunt", frame)

                print(f"\nMission Completed! Reached: {self.target_display_name}")

                time.sleep(3.0)
                self.running = False
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                self.running = False
                break

        cv2.destroyAllWindows()
        self.stop_robot()

    def stop(self):
        self.running = False
        self.stop_robot()


def main(args=None):
    print("OpenCV Version:", cv2.__version__)
    rclpy.init(args=args)
    node = ObjectHuntNode()
    try:
        node.display_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
