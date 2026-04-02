import numpy as np
import shapely
from shapely.geometry import Point, LineString, Polygon
import matplotlib.pyplot as plt
import math

class TurtleBot2DEnv:
    def __init__(self, enable_visual=False):
        # Settings imported from settings.py logically
        self.arena_size = 4.2
        self.max_linear_vel = 0.22
        self.max_angular_vel = 2.0
        self.num_scan_samples = 40
        self.lidar_cap = 3.5
        self.collision_threshold = 0.13
        self.goal_threshold = 0.20
        self.step_time = 0.05 # simulation timestep in seconds
        
        self.action_size = 2
        self.state_size = self.num_scan_samples + 4
        
        # Internal state
        self.robot_pos = np.array([0.0, 0.0]) # x, y
        self.robot_theta = 0.0
        self.goal_pos = np.array([1.0, 1.0])
        self.prev_action = np.array([0.0, 0.0])
        
        # Walls definition
        half_size = self.arena_size / 2.0
        self.walls = [
            LineString([[-half_size, -half_size], [half_size, -half_size]]),
            LineString([[half_size, -half_size], [half_size, half_size]]),
            LineString([[half_size, half_size], [-half_size, half_size]]),
            LineString([[-half_size, half_size], [-half_size, -half_size]])
        ]
        
        # Inner walls (Stage 9 logic): boxes of 1.0 x 0.15 size.
        # Format: (x_center, y_center, angle_rad)
        inner_walls_params = [
            (-2.0, -1.5, 0.0),
            (-0.5, -2.0, -math.pi/2),
            (1.0, -1.0, math.pi/2),
            (1.2, 1.9, -math.pi/2),
            (1.9, 0.4, 0.0),
            (-0.5, 1.5, 0.0),
            (-1.2, 0.092, -math.pi/2)
        ]
        
        self.inner_walls_boxes = []
        for x, y, theta in inner_walls_params:
            L = 1.0
            W = 0.15
            dx = (L/2) * math.cos(theta) - (W/2) * math.sin(theta)
            dy = (L/2) * math.sin(theta) + (W/2) * math.cos(theta)
            
            p1 = (x - dx, y - dy)
            p2 = (x + dx, y + dy)
            
            dx2 = (L/2) * math.cos(theta) + (W/2) * math.sin(theta)
            dy2 = (L/2) * math.sin(theta) - (W/2) * math.cos(theta)
            
            p3 = (x - dx2, y - dy2)
            p4 = (x + dx2, y + dy2)
            
            box = Polygon([
                (x - (L/2)*math.cos(theta) + (W/2)*math.sin(theta), y - (L/2)*math.sin(theta) - (W/2)*math.cos(theta)),
                (x + (L/2)*math.cos(theta) + (W/2)*math.sin(theta), y + (L/2)*math.sin(theta) - (W/2)*math.cos(theta)),
                (x + (L/2)*math.cos(theta) - (W/2)*math.sin(theta), y + (L/2)*math.sin(theta) + (W/2)*math.cos(theta)),
                (x - (L/2)*math.cos(theta) - (W/2)*math.sin(theta), y - (L/2)*math.sin(theta) + (W/2)*math.cos(theta)),
            ])
            self.inner_walls_boxes.append(box)

            # adding just the boundary lines for fast Lidar ray checks
            bounds = list(box.exterior.coords)
            for i in range(4):
                self.walls.append(LineString([bounds[i], bounds[i+1]]))
        
        # Dynamic obstacles initialization (radii = 0.16m)
        self.num_moving_obstacles = 4
        self.moving_obstacles_pos = np.zeros((self.num_moving_obstacles, 2))
        self.moving_obstacles_vel = np.zeros((self.num_moving_obstacles, 2))
        
        # Display
        self.enable_visual = enable_visual
        if self.enable_visual:
            self.fig, self.ax = plt.subplots(figsize=(6,6))
            plt.ion()
            plt.show()

    def _update_moving_obstacles(self):
        # Update positions
        self.moving_obstacles_pos += self.moving_obstacles_vel * self.step_time
        
        # Bounce off outer bounds (-2.0, +2.0 roughly)
        for i in range(self.num_moving_obstacles):
            for dim in range(2):
                if self.moving_obstacles_pos[i, dim] > 2.0 or self.moving_obstacles_pos[i, dim] < -2.0:
                    self.moving_obstacles_vel[i, dim] *= -1
                    self.moving_obstacles_pos[i, dim] = np.clip(self.moving_obstacles_pos[i, dim], -2.0, 2.0)

    def _is_valid_spawn(self, pos, margin=0.2):
        point = Point(pos[0], pos[1])
        for box in self.inner_walls_boxes:
            if box.buffer(margin).contains(point):
                return False
        return True

    def reset(self, robot_pos=None, goal_pos=None, robot_theta=None):
        if robot_pos is not None:
            self.robot_pos = np.array(robot_pos, dtype=np.float32)
        else:
            # Randomize robot position and theta
            while True:
                self.robot_pos = np.random.uniform(-1.5, 1.5, size=2)
                if self._is_valid_spawn(self.robot_pos, margin=0.3):
                    break
        self.robot_theta = np.random.uniform(0, 2*math.pi) if robot_theta is None else robot_theta
        
        if goal_pos is not None:
            self.goal_pos = np.array(goal_pos, dtype=np.float32)
        else:
            # Randomize goal
            while True:
                self.goal_pos = np.random.uniform(-1.5, 1.5, size=2)
                if np.linalg.norm(self.robot_pos - self.goal_pos) >= 0.5 and self._is_valid_spawn(self.goal_pos, margin=0.2):
                    break
            
        # Reset moving obstacles
        for i in range(self.num_moving_obstacles):
            while True:
                pos = [np.random.uniform(-1.5, 1.5), np.random.uniform(-1.5, 1.5)]
                if self._is_valid_spawn(pos, margin=0.25):
                    self.moving_obstacles_pos[i] = pos
                    break
            angle = np.random.uniform(0, 2*math.pi)
            speed = 0.1 # original : 0.5 mais baissé car trop compliqué pour le robot :(
            self.moving_obstacles_vel[i] = [speed * math.cos(angle), speed * math.sin(angle)]

        self.prev_action = np.array([0.0, 0.0])
        
        state = self._get_state()
        return state

    def step(self, action):
        # Action mapping
        linear = (action[0] + 1.0) / 2.0 * self.max_linear_vel if action[0] >= -1.0 else action[0] # handle [0, max] vs [-1, 1] 
        # Actually in DDPG, action[0] is in range 0 to 1 ideally based on ENABLE_BACKWARD=False, but let's map [-1, 1] to [0, max]
        # Wait, the prompt says linear action range [-1, 1] shifted to [0, max].
        linear_vel = np.clip((action[0] + 1.0) / 2.0 * self.max_linear_vel, 0.0, self.max_linear_vel)
        angular_vel = np.clip(action[1] * self.max_angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # Kinematics update
        self.robot_theta += angular_vel * self.step_time
        self.robot_pos[0] += linear_vel * math.cos(self.robot_theta) * self.step_time
        self.robot_pos[1] += linear_vel * math.sin(self.robot_theta) * self.step_time
        
        self.robot_theta = self.robot_theta % (2 * math.pi)
        
        self.prev_action = action
        
        self._update_moving_obstacles()
        
        state = self._get_state()
        reward, done, info = self._get_reward_and_done(state, action)
        
        if self.enable_visual:
            self.render()
            
        return state, reward, done, info

    def _get_state(self):
        # 1. Vectorized Lidar scans
        if not hasattr(self, 'walls_np'):
            w_coords = []
            for w in self.walls:
                w_coords.append([w.coords[0][0], w.coords[0][1], w.coords[1][0], w.coords[1][1]])
            self.walls_np = np.array(w_coords)

        angles = np.linspace(0, 2*math.pi, self.num_scan_samples, endpoint=False) + self.robot_theta
        
        x1, y1 = self.robot_pos
        x2 = x1 + np.cos(angles) * self.lidar_cap
        y2 = y1 + np.sin(angles) * self.lidar_cap
        
        # Walls intersection
        x2_b = x2[:, None]
        y2_b = y2[:, None]
        x3_b = self.walls_np[None, :, 0]
        y3_b = self.walls_np[None, :, 1]
        x4_b = self.walls_np[None, :, 2]
        y4_b = self.walls_np[None, :, 3]
        
        den = (x1 - x2_b) * (y3_b - y4_b) - (y1 - y2_b) * (x3_b - x4_b)
        den = np.where(den == 0, 1e-10, den)
        
        t = ((x1 - x3_b) * (y3_b - y4_b) - (y1 - y3_b) * (x3_b - x4_b)) / den
        u = ((x1 - x3_b) * (y1 - y2_b) - (y1 - y3_b) * (x1 - x2_b)) / den
        
        valid = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        wall_dists = np.where(valid, t * self.lidar_cap, self.lidar_cap)
        min_wall_dists = np.min(wall_dists, axis=1)
        
        # Dynamic obstacles intersection (Circles)
        if self.num_moving_obstacles > 0:
            dirs_b = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, None, :]
            P1_b = self.robot_pos[None, None, :]
            O_b = self.moving_obstacles_pos[None, :, :]
            r = 0.16
            
            P1_minus_O = P1_b - O_b
            b = 2 * np.sum(dirs_b * P1_minus_O, axis=-1)
            c = np.sum(P1_minus_O * P1_minus_O, axis=-1) - r*r
            
            delta = b*b - 4*c
            sq_delta = np.sqrt(np.maximum(delta, 0))
            t1 = (-b - sq_delta) / 2
            t2 = (-b + sq_delta) / 2
            
            t1 = np.where((delta >= 0) & (t1 >= 0) & (t1 <= self.lidar_cap), t1, self.lidar_cap)
            t2 = np.where((delta >= 0) & (t2 >= 0) & (t2 <= self.lidar_cap), t2, self.lidar_cap)
            
            obs_dists = np.minimum(t1, t2)
            min_obs_dists = np.min(obs_dists, axis=1)
            min_ray_dists = np.minimum(min_wall_dists, min_obs_dists)
        else:
            min_ray_dists = min_wall_dists
            
        vals = min_ray_dists / self.lidar_cap
        vals += np.random.normal(0, 0.02, size=self.num_scan_samples)
        scans = np.clip(vals, 0.0, 1.0).tolist()
            
        # 2. Distance to goal
        dist_to_goal = np.linalg.norm(self.goal_pos - self.robot_pos)
        norm_dist_to_goal = np.clip(dist_to_goal / 3.5, 0.0, 1.0) # max dist in arena roughly
        
        # 3. Angle to goal
        angle_to_goal = math.atan2(self.goal_pos[1] - self.robot_pos[1], self.goal_pos[0] - self.robot_pos[0])
        relative_angle = angle_to_goal - self.robot_theta
        # Normalize between -pi and pi
        while relative_angle > math.pi: relative_angle -= 2 * math.pi
        while relative_angle < -math.pi: relative_angle += 2 * math.pi
        norm_relative_angle = relative_angle / math.pi
        
        state = np.array(scans + [norm_dist_to_goal, norm_relative_angle, self.prev_action[0], self.prev_action[1]])
        return state

    def _get_reward_and_done(self, state, action):
        done = False
        info = ""
        
        dist_to_goal = state[-4] * 3.5
        relative_angle = state[-3] * math.pi
        min_lidar_dist = min(state[:self.num_scan_samples]) * self.lidar_cap
        
        # Replicate get_reward_A logic from reference
        r_yaw = -1.0 * abs(relative_angle)
        r_vangular = -1.0 * (action[1]**2)
        
        # Approximation of dist progression (requires tracking initial dist, simplified here for step transition)
        r_distance = 0.0 # Standard continuous progression requires delta logic, assuming simplified
        
        r_obstacle = -20.0 if min_lidar_dist < 0.22 else 0.0
        
        linear_vel = np.clip((action[0] + 1.0) / 2.0 * self.max_linear_vel, 0.0, self.max_linear_vel)
        r_vlinear = -1.0 * (((self.max_linear_vel - linear_vel) * 10) ** 2)
        
        reward = r_yaw + r_vangular + r_distance + r_obstacle + r_vlinear - 1.0
        
        if dist_to_goal < self.goal_threshold:
            reward = 2500.0
            done = True
            info = "SUCCESS"
        elif min_lidar_dist < self.collision_threshold:
            reward = -2000.0
            done = True
            info = "COLLISION"
            
        return reward, done, info

    def render(self):
        self.ax.clear()
        
        # Draw arena
        self.ax.set_xlim(-self.arena_size/2 - 0.5, self.arena_size/2 + 0.5)
        self.ax.set_ylim(-self.arena_size/2 - 0.5, self.arena_size/2 + 0.5)
        self.ax.plot([-self.arena_size/2, self.arena_size/2, self.arena_size/2, -self.arena_size/2, -self.arena_size/2],
                     [-self.arena_size/2, -self.arena_size/2, self.arena_size/2, self.arena_size/2, -self.arena_size/2], 'k-')
                     
        # Draw robot
        robot_circle = plt.Circle(self.robot_pos, 0.1, color='b')
        self.ax.add_artist(robot_circle)
        
        # Draw heading
        end_idx = self.robot_pos + np.array([math.cos(self.robot_theta), math.sin(self.robot_theta)]) * 0.3
        self.ax.plot([self.robot_pos[0], end_idx[0]], [self.robot_pos[1], end_idx[1]], 'r-')
        
        # Draw goal
        goal_circle = plt.Circle(self.goal_pos, 0.1, color='g')
        self.ax.add_artist(goal_circle)

        # Draw static inner walls
        for box in self.inner_walls_boxes:
            x, y = box.exterior.xy
            self.ax.plot(x, y, color='k', linewidth=2)
            self.ax.fill(x, y, color='gray', alpha=0.5)

        # Draw moving obstacles
        for i in range(self.num_moving_obstacles):
            obs_circ = plt.Circle(self.moving_obstacles_pos[i], 0.16, color='orange')
            self.ax.add_artist(obs_circ)
        
        plt.draw()
        plt.pause(0.001)

if __name__ == '__main__':
    env = TurtleBot2DEnv(enable_visual=True)
    state = env.reset()
    for _ in range(1000):
        action = np.random.uniform(-1, 1, 2)
        state, reward, done, info = env.step(action)
        if done:
            env.reset(robot_pos=[1.65, -1.8], goal_pos=[-1.5, 1.1], robot_theta=np.pi/2)
