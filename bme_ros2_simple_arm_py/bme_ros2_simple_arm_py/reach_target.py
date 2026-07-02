#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from bme_ros2_simple_arm_py.test_inverse_kinematics import inverse_kinematics, forward_kinematics

JOINT_NAMES = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_joint',
    'left_finger_joint',
    'right_finger_joint',
]


class ReachTargetNode(Node):
    '''
    Bypasses MoveIt entirely: computes joint angles with the hand-derived
    inverse kinematics for the 4-DOF arm and publishes them straight to the
    arm_controller (JointTrajectoryController) hardware interface.
    '''

    def __init__(self):
        super().__init__('reach_target_node')

        self.declare_parameter('target_x', 0.4)
        self.declare_parameter('target_y', 0.2)
        self.declare_parameter('target_z', 0.15)
        self.declare_parameter('gripper_angle', 0.0)
        self.declare_parameter('gripper_status', 'closed')
        self.declare_parameter('move_time', 4.0)

        target = [
            self.get_parameter('target_x').value,
            self.get_parameter('target_y').value,
            self.get_parameter('target_z').value,
        ]
        gripper_angle = self.get_parameter('gripper_angle').value
        gripper_status = self.get_parameter('gripper_status').value
        self.move_time = self.get_parameter('move_time').value

        self.get_logger().info(
            f'Target TCP coordinate: {target}, gripper_angle={gripper_angle}, '
            f'gripper_status={gripper_status}'
        )

        self.joint_angles = inverse_kinematics(target, gripper_status, gripper_angle)
        reached = forward_kinematics(self.joint_angles)

        self.get_logger().info(
            'Hand-derived IK solution (rad): '
            f'shoulder_pan={self.joint_angles[0]:.4f}, '
            f'shoulder_lift={self.joint_angles[1]:.4f}, '
            f'elbow={self.joint_angles[2]:.4f}, '
            f'wrist={self.joint_angles[3]:.4f}, '
            f'fingers={self.joint_angles[4]:.4f}'
        )
        self.get_logger().info(
            'Hand-derived IK solution (deg): '
            f'shoulder_pan={math.degrees(self.joint_angles[0]):.2f}, '
            f'shoulder_lift={math.degrees(self.joint_angles[1]):.2f}, '
            f'elbow={math.degrees(self.joint_angles[2]):.2f}, '
            f'wrist={math.degrees(self.joint_angles[3]):.2f}'
        )
        self.get_logger().info(f'Forward-kinematics check (should match target): {reached}')

        self.publisher = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)
        self.published = False
        self.timer = self.create_timer(0.5, self.try_publish)

        self.done = False
        self.ticks_since_publish = 0

    def try_publish(self):
        if self.published:
            # Keep spinning a little longer after publishing so the message
            # actually reaches the controller before the node exits.
            self.ticks_since_publish += 1
            if self.ticks_since_publish >= 3:
                self.done = True
            return

        # Wait until the arm_controller has actually subscribed, otherwise
        # the first trajectory message is silently dropped.
        if self.publisher.get_subscription_count() == 0:
            self.get_logger().info('Waiting for arm_controller to come up...')
            return

        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.positions = list(self.joint_angles)
        seconds = int(self.move_time)
        point.time_from_start = Duration(sec=seconds, nanosec=int((self.move_time - seconds) * 1e9))

        msg.points.append(point)
        self.publisher.publish(msg)
        self.published = True
        self.get_logger().info(f'Published JointTrajectory to /arm_controller/joint_trajectory: {point.positions}')


def main(args=None):
    rclpy.init(args=args)
    node = ReachTargetNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
