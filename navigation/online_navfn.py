"""Nonblocking ROS lifecycle and planning client. Never advances physics."""
import subprocess
import math

class OnlineNavFn:
    def __init__(self, root, folder, stack, shutdown):
        from lifecycle_msgs.srv import ChangeState
        from nav2_msgs.action import ComputePathToPose
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        log = stack.enter_context((folder/'nav2.log').open('xb'))
        self.proc = subprocess.Popen(['bash','-c','source scripts/ros_subprocess.bash && '
            'exec ros2 run nav2_planner planner_server --ros-args '
            '--params-file configs/navigation/nav2_online.yaml'], cwd=root,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stack.callback(shutdown, self.proc)
        self.node = Node('live_navfn_client')
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.lifecycle = self.node.create_client(ChangeState, '/planner_server/change_state')
        self.change, self.compute = ChangeState.Request, ComputePathToPose.Goal
        self.client = ActionClient(self.node, ComputePathToPose, '/compute_path_to_pose')
        self.phase = 'config'
        self.pending = None
        self.result = None
        self.sent = None
        stack.callback(self.close)

    def close(self):
        self.client.destroy()
        self.executor.shutdown()
        self.node.destroy_node()

    @property
    def ready(self):
        return self.phase == 'idle' and self.client.server_is_ready()

    def poll(self, now):
        if self.proc.poll() is not None:
            raise RuntimeError('Planner exited, see nav2.log')
        self.executor.spin_once(timeout_sec=0.)
        if self.pending is not None:
            if not self.pending.done():
                if now-self.sent > 10.:
                    raise RuntimeError('NavFn timeout during '+self.phase)
                return
            reply = self.pending.result()
            self.pending = None
            if self.phase in ('config','activate'):
                if not reply.success:
                    raise RuntimeError('NavFn lifecycle failure during '+self.phase)
                self.phase = 'activate' if self.phase == 'config' else 'idle'
            elif self.phase == 'request' and reply.accepted:
                self.pending = reply.get_result_async()
                self.phase = 'result'
            else:
                poses = reply.result.path.poses if self.phase == 'result' and reply.status == 4 else []
                self.result = [[p.pose.position.x,p.pose.position.y] for p in poses]
                self.phase = 'idle'
        if self.phase in ('config','activate') and self.lifecycle.service_is_ready():
            req = self.change()
            req.transition.id = 1 if self.phase == 'config' else 3
            self.pending = self.lifecycle.call_async(req)
            self.sent = now

    def plan(self, now, pose, goal):
        if not self.ready or self.result is not None:
            raise RuntimeError('Planner busy')
        req = self.compute()
        req.use_start = True
        req.planner_id = 'GridBased'
        for msg, pt, yaw in ((req.start,pose,pose[2]), (req.goal,goal,0.)):
            msg.header.frame_id = 'map'
            msg.pose.position.x, msg.pose.position.y = map(float,pt[:2])
            msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        self.sent = now
        self.phase = 'request'
        self.pending = self.client.send_goal_async(req)
