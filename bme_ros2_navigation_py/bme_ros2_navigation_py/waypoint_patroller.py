import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import FollowWaypoints
from geometry_msgs.msg import PoseStamped
from tf_transformations import quaternion_from_euler


WAYPOINTS = [
    (0.893, 1.133, 0.766),
    (0.818, -0.945, -0.876),
    (-0.763, -0.099, 3.127),
]


class WaypointPatroller(Node):
    def __init__(self):
        super().__init__('waypoint_patroller')
        self._action_client = ActionClient(self, FollowWaypoints, 'follow_waypoints')
        self._last_waypoint_idx = -1

    def _make_pose(self, x, y, theta):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, theta)
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]
        return pose

    def start_patrol(self):
        self.get_logger().info('Waiting for follow_waypoints action server...')
        self._action_client.wait_for_server()

        goal = FollowWaypoints.Goal()
        goal.poses = [self._make_pose(x, y, t) for x, y, t in WAYPOINTS]

        send_future = self._action_client.send_goal_async(
            goal,
            feedback_callback=self._feedback_callback
        )
        send_future.add_done_callback(self._goal_response_callback)

    def _goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected by Nav2.')
            rclpy.shutdown()
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_callback)

    def _feedback_callback(self, feedback_msg):
        idx = feedback_msg.feedback.current_waypoint
        if idx != self._last_waypoint_idx:
            if self._last_waypoint_idx >= 0:
                self.get_logger().info(f'Waypoint {self._last_waypoint_idx + 1} Reached!')
            self._last_waypoint_idx = idx
            self.get_logger().info(f'Navigating to Waypoint {idx + 1}...')

    def _result_callback(self, future):
        if self._last_waypoint_idx >= 0:
            self.get_logger().info(f'Waypoint {self._last_waypoint_idx + 1} Reached!')

        result = future.result().result
        if result.missed_waypoints:
            self.get_logger().warn(f'Missed waypoints: {list(result.missed_waypoints)}')
        else:
            self.get_logger().info('Patrol complete. All waypoints reached successfully!')
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = WaypointPatroller()
    node.start_patrol()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
