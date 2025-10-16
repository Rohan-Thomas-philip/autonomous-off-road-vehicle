Python 3.8.10 (tags/v3.8.10:3d8993a, May  3 2021, 11:48:03) [MSC v.1928 64 bit (AMD64)] on win32
Type "help", "copyright", "credits" or "license()" for more information.
>>> import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
import matplotlib.image as mpimg
import os
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import time

def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

def normalize_angle_difference(angle_diff):
    while angle_diff > np.pi:
        angle_diff -= 2.0 * np.pi
    while angle_diff < -np.pi:
        angle_diff += 2.0 * np.pi
    return angle_diff

def create_rotation_matrix(angle):
    cos_t, sin_t = np.cos(angle), np.sin(angle)
    return np.array([[cos_t, -sin_t], [sin_t, cos_t]])

def interpolate_angle(cur_ang, tgt_ang, interp_factor=0.1):
    delta = normalize_angle_difference(tgt_ang - cur_ang)
    return cur_ang + delta * interp_factor

class ExtendedKalmanFilter:
    def __init__(self, initial_state, initial_covariance, process_noise_cov, measurement_noise_cov):
        self.state = initial_state  
        self.covariance = initial_covariance
        self.process_noise_cov = process_noise_cov
        self.measurement_noise_cov = measurement_noise_cov
        
    def predict(self, dt, control_input=None):
        prev_state = self.state.copy()
        self.state = self.motion_model(prev_state, dt, control_input)
        
        F = self.motion_model_jacobian(prev_state, dt, control_input)
        
        self.covariance = F @ self.covariance @ F.T + self.process_noise_cov * dt
        
    def update(self, measurement, measurement_function, measurement_jacobian):
        predicted_measurement = measurement_function(self.state)
        
        innovation = measurement - predicted_measurement
        
        if len(innovation) == 3 and len(self.state) == 4:
            innovation[2] = normalize_angle_difference(innovation[2])
        
        H = measurement_jacobian(self.state)
        
        S = H @ self.covariance @ H.T + self.measurement_noise_cov
        
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        self.state = self.state + K @ innovation
        
        if len(self.state) >= 3:
            self.state[2] = normalize_angle(self.state[2])
        
        I = np.eye(len(self.state))
        self.covariance = (I - K @ H) @ self.covariance @ (I - K @ H).T + K @ self.measurement_noise_cov @ K.T
        
    def motion_model(self, state, dt, control_input=None):
        x, y, theta, v = state
        
        if control_input is not None:
            acceleration, steering_rate = control_input
            v += acceleration * dt
            theta += steering_rate * dt
        
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta = normalize_angle(theta)  
        
        return np.array([x, y, theta, v])
    
    def motion_model_jacobian(self, state, dt, control_input=None):
        x, y, theta, v = state
        
        F = np.eye(4)
        
        F[0, 2] = -v * np.sin(theta) * dt  
        F[0, 3] = np.cos(theta) * dt       
        F[1, 2] = v * np.cos(theta) * dt   
        F[1, 3] = np.sin(theta) * dt      
        
        return F

class ParticleFilter:
    def __init__(self, num_particles, initial_state, state_std, measurement_std):
        self.num_particles = num_particles
        self.particles = np.tile(initial_state, (num_particles, 1)) + np.random.randn(num_particles, len(initial_state)) * state_std
        self.weights = np.ones(num_particles) / num_particles
        self.state = initial_state
        self.covariance = np.diag(state_std ** 2)
        self.measurement_std = measurement_std
        self.resample_threshold = self.num_particles / 3
        
    def predict(self, dt, control_input=None, process_noise_std=None):
        if process_noise_std is None:
            process_noise_std = np.array([0.001, 0.001, 0.002, 0.005])
            
        for i in range(self.num_particles):
            self.particles[i] = self.motion_model(self.particles[i], dt, control_input)
            
            if process_noise_std is not None:
                noise = np.random.randn(len(self.particles[i])) * process_noise_std * np.sqrt(dt)
                self.particles[i] += noise
                
                if len(self.particles[i]) >= 3:
                    self.particles[i, 2] = normalize_angle(self.particles[i, 2])
    
    def constrain_particles(self, reference_pos, max_distance=1.0):
        for i in range(self.num_particles):
            dist = np.linalg.norm(self.particles[i, :2] - reference_pos)
            if dist > max_distance:
                direction = (self.particles[i, :2] - reference_pos) / (dist + 1e-10)
                self.particles[i, :2] = reference_pos + direction * max_distance * 0.8
                self.weights[i] *= 0.5
        self.weights /= np.sum(self.weights)
        
    def update(self, measurement, measurement_function):
        for i in range(self.num_particles):
            predicted_measurement = measurement_function(self.particles[i])
            
            likelihood = self.measurement_likelihood(measurement, predicted_measurement)
            
            self.weights[i] *= likelihood
        
        if np.sum(self.weights) < 1e-10:
            self.weights = np.ones(self.num_particles) / self.num_particles
        else:
            self.weights /= np.sum(self.weights)
        
        self.state = np.sum(self.particles * self.weights[:, np.newaxis], axis=0)
        
        if len(self.state) >= 3:
            self.state[2] = normalize_angle(self.state[2])
        
        diff = self.particles - self.state
        
        for i in range(len(diff)):
            if len(diff[i]) >= 3:
                diff[i, 2] = normalize_angle_difference(diff[i, 2])
                
        self.covariance = np.sum(self.weights[:, np.newaxis, np.newaxis] * 
                                 np.array([np.outer(d, d) for d in diff]), axis=0)
        
        if self.effective_sample_size() < self.resample_threshold:
            self.resample_with_regularization()
        
    def resample_with_regularization(self):
        indices = np.zeros(self.num_particles, dtype=int)
        
        cumsum_weights = np.cumsum(self.weights)
        u0 = np.random.uniform(0, 1.0 / self.num_particles)
        
        for i in range(self.num_particles):
            u = u0 + i / self.num_particles
            while indices[i] < len(cumsum_weights) - 1 and u > cumsum_weights[indices[i]]:
                indices[i] += 1
        
        resampled_particles = self.particles[indices].copy()
        
        h = 0.02
        if self.num_particles > 0:
            h *= (4 / (3 * self.num_particles)) ** 0.2
        
        for i in range(len(self.state)):
            cov_i = np.sqrt(self.covariance[i, i]) * h
            if i == 2 and len(self.state) >= 3:
                continue
            
            jitter = np.random.normal(0, cov_i, self.num_particles)
            resampled_particles[:, i] += jitter
            
        if len(self.state) >= 3:
            resampled_particles[:, 2] = normalize_angle(resampled_particles[:, 2])
            
        self.particles = resampled_particles
        self.weights = np.ones(self.num_particles) / self.num_particles
        
    def effective_sample_size(self):
        return 1.0 / np.sum(self.weights ** 2)
    
    def motion_model(self, state, dt, control_input=None):
        x, y, theta, v = state
        
        if control_input is not None:
            acceleration, steering_rate = control_input
            v += acceleration * dt
            theta += steering_rate * dt
        
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta = normalize_angle(theta)  
        
        return np.array([x, y, theta, v])
    
    def measurement_likelihood(self, actual, predicted):
        error = actual - predicted
        
        if len(error) >= 3:
            error[2] = normalize_angle_difference(error[2])
            
        mahalanobis_dist = np.sum((error / self.measurement_std) ** 2)
        
        likelihood = np.exp(-0.5 * mahalanobis_dist * 0.5)
        
        return likelihood

class Camera:
    def __init__(self, field_of_view=60, range=25, resolution=(640, 480), position="front"):
        self.field_of_view = field_of_view * np.pi / 180
        self.range = range
        self.resolution = resolution
        self.position = position
        self.detected_objects = []
        self.sprites = self.load_sprites()
        
    def load_sprites(self):
        sprites = {}
        try:
            if os.path.exists('human.png'):
                sprites['human'] = mpimg.imread('human.png')
            else:
                placeholder = np.ones((100, 50, 4))
                placeholder[:, :, 0] = 0.8
                placeholder[:, :, 1:3] = 0.2
                placeholder[:, :, 3] = 1.0
                sprites['human'] = placeholder
                
            hole_placeholder = np.ones((100, 100, 4))
            hole_placeholder[:, :, 0:3] = 0.1  
            hole_placeholder[:, :, 3] = 1.0
            sprites['hole'] = hole_placeholder
        except Exception as e:
            placeholder = np.ones((100, 50, 4))
            placeholder[:, :, 0] = 0.8
            placeholder[:, :, 1:3] = 0.2
            placeholder[:, :, 3] = 1.0
            sprites['human'] = placeholder
            
            hole_placeholder = np.ones((100, 100, 4))
            hole_placeholder[:, :, 0:3] = 0.1  
            hole_placeholder[:, :, 3] = 1.0
            sprites['hole'] = hole_placeholder
        return sprites
        
    def detect_objects(self, car_pos, car_ang, obstacles, holes=None):
        self.detected_objects = []
        cam_dir = np.array([np.cos(car_ang), np.sin(car_ang)])
        
        for obs in obstacles:
            obs_vec = obs.position - car_pos
            dist = np.linalg.norm(obs_vec)
            if dist > self.range: continue
            obs_dir = obs_vec / dist
            ang_to_obs = np.arccos(np.clip(np.dot(cam_dir, obs_dir), -1.0, 1.0))
            
            if ang_to_obs <= self.field_of_view / 2:
                rel_ang = ang_to_obs
                if np.cross(cam_dir, obs_dir) < 0: rel_ang = -rel_ang
                
                x_pos = int((rel_ang + self.field_of_view/2) / self.field_of_view * self.resolution[0])
                y_pos = int((1 - dist/self.range) * self.resolution[1])
                conf = 1.0 - dist/self.range * 0.6
                rel_pos = np.dot(create_rotation_matrix(-car_ang), obs_vec)
                
                self.detected_objects.append({
                    'type': "human", 'confidence': conf, 'distance': dist,
                    'angle': rel_ang, 'position': obs.position,
                    'image_pos': (x_pos, y_pos), 'relative_position': rel_pos,
                    'obstacle': obs, 'sprite_matched': True,
                    'sensor': self.position
                })
        
        if holes:
            for hole in holes:
                hole_vec = hole.position - car_pos
                dist = np.linalg.norm(hole_vec)
                if dist > self.range: continue
                hole_dir = hole_vec / dist
                ang_to_hole = np.arccos(np.clip(np.dot(cam_dir, hole_dir), -1.0, 1.0))
                
                if ang_to_hole <= self.field_of_view / 2:
                    rel_ang = ang_to_hole
                    if np.cross(cam_dir, hole_dir) < 0: rel_ang = -rel_ang
                    
                    x_pos = int((rel_ang + self.field_of_view/2) / self.field_of_view * self.resolution[0])
                    y_pos = int((1 - dist/self.range) * self.resolution[1])
                    conf = 1.0 - dist/self.range * 0.6
                    rel_pos = np.dot(create_rotation_matrix(-car_ang), hole_vec)
                    
                    self.detected_objects.append({
                        'type': "hole", 'confidence': conf, 'distance': dist,
                        'angle': rel_ang, 'position': hole.position,
                        'image_pos': (x_pos, y_pos), 'relative_position': rel_pos,
                        'obstacle': hole, 'sprite_matched': True,
                        'sensor': self.position
                    })
                        
        return self.detected_objects
    
    def render_camera_view(self, ax):
        cam_ax = ax.inset_axes([0.05, 0.05, 0.3, 0.2])
        cam_ax.set_facecolor((0.9, 0.9, 0.9))
        cam_ax.add_patch(patches.Rectangle((0, 0), self.resolution[0], self.resolution[1], facecolor='black', alpha=0.8))
        
        for i in range(1, 10):
            y = i * self.resolution[1] / 10
            width = (11 - i) * self.resolution[0] / 10
            x_start = (self.resolution[0] - width) / 2
            cam_ax.add_patch(patches.Rectangle((x_start, y), width, 1, facecolor='gray', alpha=0.3))
            
        for obj in self.detected_objects:
            scale = 1.5 * (1 - obj['distance']/self.range)
            sprite_key = obj['type'].split('_')[0]
            sprite = self.sprites.get(sprite_key)
            if sprite is not None:
                im = OffsetImage(sprite, zoom=scale)
                ab = AnnotationBbox(im, (obj['image_pos'][0], obj['image_pos'][1]), frameon=False)
                cam_ax.add_artist(ab)
                
            box_w, box_h = 100 * scale, 150 * scale
            if obj['type'] == 'hole':  
                box_w, box_h = 120 * scale, 120 * scale
            x, y = obj['image_pos'][0] - box_w/2, obj['image_pos'][1] - box_h/2
            
            box_color = 'red' if obj['type'] == 'hole' else 'lime'
            if not obj.get('sprite_matched', False):
                box_color = 'yellow'
                
            cam_ax.add_patch(patches.Rectangle((x, y), box_w, box_h, fill=False, edgecolor=box_color, linewidth=2))
            label = f"{obj['type']} {obj['confidence']:.2f}"
            
            label_bg = 'red' if obj['type'] == 'hole' else 'green'
            if not obj.get('sprite_matched', False):
                label_bg = 'orange'
                
            cam_ax.text(x, y-10, label, color='white', fontsize=8, bbox=dict(facecolor=label_bg, alpha=0.5))
        
        cam_ax.set_xlim(0, self.resolution[0])
        cam_ax.set_ylim(0, self.resolution[1])
        cam_ax.set_xticks([])
        cam_ax.set_yticks([])
        cam_ax.set_title(f"{self.position.capitalize()} Camera View", fontsize=8)

class GPS:
    def __init__(self, init_pos, gps_error_std=0.05, smoothing_window=3, lateral_offset=0.05):
        self.true_positions = [init_pos.copy()]
        self.gps_positions = [init_pos.copy()]
        self.gps_error_std = gps_error_std
        self.smoothing_window = smoothing_window
        self.raw_gps_positions = [init_pos.copy()]
        self.lateral_offset = lateral_offset
        self.path_angle_offset = 0
    
    def update_position(self, true_pos, cur_angle):
        self.true_positions.append(true_pos.copy())
        offset_rot = create_rotation_matrix(cur_angle + np.pi/2)
        lat_offset_vec = np.dot(offset_rot, [self.lateral_offset, 0])
        noisy_pos = true_pos + lat_offset_vec + np.random.normal(0, self.gps_error_std, 2)
        self.raw_gps_positions.append(noisy_pos)
        
        window = min(len(self.raw_gps_positions), self.smoothing_window)
        self.gps_positions.append(np.mean(self.raw_gps_positions[-window:], axis=0))

class HumanObstacle:
    def __init__(self, position, angle=0):
        self.position = np.array(position)
        self.angle = angle
        self.radius = 2.0
        self.body_width = 0.6
        self.body_height = 1.2
        self.head_radius = 0.3
        self.type = "human"

    def get_human_shape(self):
        w, h = self.body_width, self.body_height
        hr = self.head_radius
        
        head = patches.Circle(self.position + [0, h + hr], hr, facecolor='tan', edgecolor='black')
        body = patches.Rectangle((self.position[0] - w/2, self.position[1]), w, h, facecolor='blue', alpha=0.7)
        
        limbs = [
            plt.Line2D([self.position[0] - w/2, self.position[0] - w*1.2], 
                      [self.position[1] + h*0.7, self.position[1] + h*0.6], color='tan', linewidth=3),
            plt.Line2D([self.position[0] + w/2, self.position[0] + w*1.2], 
                      [self.position[1] + h*0.7, self.position[1] + h*0.6], color='tan', linewidth=3),
            plt.Line2D([self.position[0] - w/3, self.position[0] - w/2], 
                      [self.position[1], self.position[1] - h*0.8], color='brown', linewidth=3),
            plt.Line2D([self.position[0] + w/3, self.position[0] + w/2], 
                      [self.position[1], self.position[1] - h*0.8], color='brown', linewidth=3)
        ]
        
        return [head, body] + limbs
        
class HoleObstacle:
    def __init__(self, position, radius=3.0, depth=2.0):
        self.position = np.array(position)
        self.radius = radius
        self.depth = depth
        self.type = "hole"
    
    def get_hole_shape(self):
        outer_circle = patches.Circle(self.position, self.radius, facecolor='black', alpha=0.7, edgecolor='dimgray')
        middle_circle = patches.Circle(self.position, self.radius * 0.8, facecolor='dimgray', alpha=0.6)
        inner_circle = patches.Circle(self.position, self.radius * 0.6, facecolor='black', alpha=0.8)
        center_circle = patches.Circle(self.position, self.radius * 0.3, facecolor='black', alpha=1.0)
        
        return [outer_circle, middle_circle, inner_circle, center_circle]
class CarSimulation:
    def __init__(self, waypoints, car_mass=1500, friction_coefficient=0.1, max_speed=10, use_filter="ekf"):
        self.position = np.array(waypoints[0])
        self.speed = 0
        self.angle = 0
        self.waypoints = waypoints + [waypoints[0]]
        self.current_waypoint_index = 1
        
        self.car_mass = car_mass
        self.friction_coefficient = friction_coefficient
        self.max_speed = max_speed
        self.current_acceleration = 0
        
        self.max_acceleration = 2.5
        self.max_deceleration = 4.0
        self.max_jerk = 1.5
        
        self.current_steering_angle = 0
        self.max_steering_angle = np.radians(30)
        self.max_steering_rate = np.radians(30)
        
        self.velocity_vector = np.zeros(2)
        self.lateral_slip = 0
        self.wheel_base = 2.8
        self.moment_of_inertia = self.car_mass * 1.5
        
        self.car_width = 4.0
        self.car_height = 1.2
        self.lidar_range = 15.0
        
        self.lidar_angles_left = np.linspace(-np.pi/2, -np.pi/6, 7)
        self.lidar_angles_front = np.linspace(-np.pi/6, np.pi/6, 7)
        self.lidar_angles_right = np.linspace(np.pi/6, np.pi/2, 7)
        self.lidar_angles = np.concatenate([self.lidar_angles_left, self.lidar_angles_front, self.lidar_angles_right])
        
        self.ir_sensor_front_range_lidar = 1.5  
        self.ir_sensor_front_range_camera = 15.0  
        self.ir_sensor_front = {"range": self.ir_sensor_front_range_lidar, "angle": 0.0}
        self.ir_sensor_bottom = {"range": 0.7, "angle": np.pi/2}  
        self.ir_sensor_left = {"range": 1.2, "angle": -np.pi/2}  
        self.ir_sensor_right = {"range": 1.2, "angle": np.pi/2}  
        self.ir_detections = []  
        
        self.confirmed_hole_detection = False
        self.side_hole_detected = False
        self.side_hole_detected_time = 0
        self.side_hole_backup_phase = False
        
        self.hole_edge_detected = False
        self.hole_edge_detected_time = 0
        self.passing_hole = False
        self.passed_hole_time = 0
        self.last_side_detection_time = 0
        self.last_detected_side = None  
        self.opposite_side_detected = False
        self.hole_passing = False
        self.hole_passing_start_time = 0
        self.hole_fully_passed = False
        self.hole_reset_delay = 0.3  
        
        wp2_pos = [(waypoints[2][0] + waypoints[3][0])/2, (waypoints[2][1] + waypoints[3][1])/2]
        wp5_pos = [(waypoints[5][0] + waypoints[6][0])/2, (waypoints[5][1] + waypoints[6][1])/2]
        self.obstacles = [
            HumanObstacle(wp2_pos, angle=np.pi/4),
            HumanObstacle(wp5_pos, angle=-np.pi/4)
        ]
        
        wp4_pos = [(waypoints[4][0] + waypoints[5][0])/2, (waypoints[4][1] + waypoints[5][1])/2]
        self.holes = [HoleObstacle(wp4_pos)]
        
        self.gps = GPS(np.array(self.position))
        
        self.camera_front = Camera(field_of_view=70, range=30, position="front")
        self.camera_left = Camera(field_of_view=60, range=25, position="left")
        self.camera_right = Camera(field_of_view=60, range=25, position="right")
        self.camera = self.camera_front  
        
        self.camera_detections = []
        
        self.lidar_enabled = True
        self.system_status = "LIDAR Enabled"
        self.prev_avoid_vec = np.zeros(2)
        
        self.detection_threshold = 0.4
        self.last_avoidance_time = 0
        self.avoidance_cooldown = 0.5
        self.emergency_avoidance = False
        
        self.display_physics_info = True
        self.physics_history = {
            'time': [0],
            'speed': [0],
            'acceleration': [0],
            'steering_rate': [0],
            'lateral_slip': [0]
        }
        
        self.display_memory = True
        self.simulation_dt = 0.1
        self.simulation_time = 0
        
        initial_state = np.array([self.position[0], self.position[1], self.angle, self.speed])
        initial_covariance = np.eye(4) * 0.01
        
        process_noise_cov = np.diag([0.005, 0.005, 0.01, 0.02])  
        measurement_noise_cov = np.diag([0.05, 0.05, 0.02])    
        self.ekf = ExtendedKalmanFilter(initial_state, initial_covariance, process_noise_cov, measurement_noise_cov)
        
        num_particles = 2000
        state_std = np.array([0.05, 0.05, 0.02, 0.05])
        measurement_std = np.array([0.05, 0.05, 0.02])
        self.pf = ParticleFilter(num_particles, initial_state, state_std, measurement_std)
        
        self.use_filter = use_filter
        self.estimated_state = initial_state
        
        self.is_backing_up = False
        self.backup_start_time = 0
        self.backup_duration = 0
        self.is_adjusting_angle = False
        self.angle_adjustment_start_time = 0
        self.angle_adjustment_duration = 0
        self.target_adjustment_angle = 0
        self.is_returning_to_path = False
        self.obstacle_passed = False
        
        self.camera_hole_confidence_boost = 2.5  
        self.camera_hole_avoid_factor = 3.5  
        self.camera_front_ir_width = np.pi/3  
        self.ir_enhanced_detections = []  
        self._current_ax = None
        
    def get_estimated_position(self):
        if self.use_filter == "ekf":
            return self.ekf.state[:2]
        else:
            return self.pf.state[:2]
        
    def get_estimated_angle(self):
        if self.use_filter == "ekf":
            return self.ekf.state[2]
        else:
            return self.pf.state[2]
        
    def get_estimated_speed(self):
        if self.use_filter == "ekf":
            return self.ekf.state[3]
        else:
            return self.pf.state[3]
        
    def get_estimated_state(self):
        if self.use_filter == "ekf":
            return self.ekf.state
        else:
            return self.pf.state

    def detect_holes_with_ir(self):
        detected = []
        front_ir_detections = []
        bottom_ir_detections = []
        left_ir_detections = []
        right_ir_detections = []
        
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        
        if self.lidar_enabled:
            self.ir_sensor_front["range"] = self.ir_sensor_front_range_lidar
            front_ir_width = np.pi/10  
        else:
            self.ir_sensor_front["range"] = self.ir_sensor_front_range_camera
            front_ir_width = self.camera_front_ir_width  
        
        self.ir_enhanced_detections = []
        
        for hole in self.holes:
            hole_vec = hole.position - estimated_position
            rot_mat = create_rotation_matrix(-estimated_angle)
            rot_vec = np.dot(rot_mat, hole_vec)
            
            dist = np.linalg.norm(hole_vec)
            ang = np.arctan2(rot_vec[1], rot_vec[0])
            
            front_ir_range = self.ir_sensor_front["range"]
            if dist <= front_ir_range and abs(ang) < front_ir_width:
                confidence = 1.0 - (dist / front_ir_range) * 0.6
                
                if not self.lidar_enabled:
                    confidence = min(1.0, confidence * self.camera_hole_confidence_boost)
                
                front_detection = {
                    'obstacle': hole,
                    'distance': dist,
                    'angle': ang,
                    'relative_position': rot_vec,
                    'sensor': 'ir_front',
                    'type': 'hole',
                    'confidence': confidence
                }
                detected.append(front_detection)
                front_ir_detections.append(front_detection)
                
                if not self.lidar_enabled:
                    self.ir_enhanced_detections.append(front_detection)
            
            bottom_ir_range = self.ir_sensor_bottom["range"]
            if dist <= hole.radius + 0.1 and dist <= bottom_ir_range:
                confidence = 1.0  
                
                bottom_detection = {
                    'obstacle': hole,
                    'distance': dist,
                    'angle': np.pi/2,  
                    'relative_position': rot_vec,
                    'sensor': 'ir_bottom',
                    'type': 'hole',
                    'confidence': confidence
                }
                detected.append(bottom_detection)
                bottom_ir_detections.append(bottom_detection)
            
            left_ir_range = self.ir_sensor_left["range"]
            if dist <= left_ir_range and ang < -np.pi/12 and ang > -np.pi/3:
                confidence = 1.0 - (dist / left_ir_range) * 0.3
                
                left_detection = {
                    'obstacle': hole,
                    'distance': dist,
                    'angle': ang,
                    'relative_position': rot_vec,
                    'sensor': 'ir_left',
                    'type': 'hole',
                    'confidence': confidence
                }
                detected.append(left_detection)
                left_ir_detections.append(left_detection)
                
                self.last_side_detection_time = self.simulation_time
                self.last_detected_side = "left"
            
            right_ir_range = self.ir_sensor_right["range"]
            if dist <= right_ir_range and ang > np.pi/12 and ang < np.pi/3:
                confidence = 1.0 - (dist / right_ir_range) * 0.3
                
                right_detection = {
                    'obstacle': hole,
                    'distance': dist,
                    'angle': ang,
                    'relative_position': rot_vec,
                    'sensor': 'ir_right',
                    'type': 'hole',
                    'confidence': confidence
                }
                detected.append(right_detection)
                right_ir_detections.append(right_detection)
                
                self.last_side_detection_time = self.simulation_time
                self.last_detected_side = "right"
        
        if front_ir_detections and bottom_ir_detections:
            closest_front = min(front_ir_detections, key=lambda x: x['distance'])
            closest_bottom = min(bottom_ir_detections, key=lambda x: x['distance'])
            
            if closest_front['obstacle'] is closest_bottom['obstacle']:
                if closest_bottom['distance'] < closest_bottom['obstacle'].radius + 0.2:
                    self.confirmed_hole_detection = True
        else:
            self.confirmed_hole_detection = False
        
        if left_ir_detections or right_ir_detections:
            if not self.side_hole_detected:
                self.side_hole_detected = True
                self.side_hole_detected_time = self.simulation_time
                
            if self.passing_hole and not self.hole_edge_detected:
                time_since_avoidance = self.simulation_time - self.side_hole_detected_time
                if time_since_avoidance > 0.6:  
                    self.hole_edge_detected = True
                    self.hole_edge_detected_time = self.simulation_time
        else:
            if self.hole_edge_detected and not self.passing_hole:
                time_since_edge = self.simulation_time - self.hole_edge_detected_time
                if time_since_edge > 0.5:  
                    self.passing_hole = True
                    self.passed_hole_time = self.simulation_time
            
            if not self.side_hole_backup_phase and (not self.passing_hole or 
                                                  (self.passing_hole and 
                                                  self.simulation_time - self.passed_hole_time > 2.0)):
                self.side_hole_detected = False
                self.hole_edge_detected = False
                self.passing_hole = False
                
        return detected

    def detect_obstacles_with_all_lidars(self):
        if not self.lidar_enabled: return []
        
        detected = []
        
        front_detected = self.detect_obstacles_with_lidar(self.lidar_angles_front, "front")
        detected.extend(front_detected)
        
        left_detected = self.detect_obstacles_with_lidar(self.lidar_angles_left, "left")
        detected.extend(left_detected)
        
        right_detected = self.detect_obstacles_with_lidar(self.lidar_angles_right, "right")
        detected.extend(right_detected)
        
        hole_detected = self.detect_holes_with_ir()
        detected.extend(hole_detected)
        
        return detected
    
    def detect_obstacles_with_lidar(self, angles, sensor_position):
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        
        detected = []
        for obs in self.obstacles:
            obs_vec = obs.position - estimated_position
            rot_mat = create_rotation_matrix(-estimated_angle)
            rot_vec = np.dot(rot_mat, obs_vec)
            
            dist = np.linalg.norm(rot_vec)
            ang = np.arctan2(rot_vec[1], rot_vec[0])
            
            in_angle_range = False
            if sensor_position == "front":
                in_angle_range = abs(ang) <= np.pi/6
            elif sensor_position == "left":
                in_angle_range = -np.pi/2 <= ang <= -np.pi/6
            elif sensor_position == "right":
                in_angle_range = np.pi/6 <= ang <= np.pi/2
            
            if (dist <= self.lidar_range and in_angle_range and dist > 0):
                detected.append({
                    'obstacle': obs, 
                    'distance': dist, 
                    'angle': ang, 
                    'relative_position': rot_vec,
                    'sensor': sensor_position,
                    'type': 'human',
                    'confidence': 1.0
                })
        
        for hole in self.holes:
            hole_vec = hole.position - estimated_position
            rot_mat = create_rotation_matrix(-estimated_angle)
            rot_vec = np.dot(rot_mat, hole_vec)
            
            dist = np.linalg.norm(rot_vec)
            ang = np.arctan2(rot_vec[1], rot_vec[0])
            
            in_angle_range = False
            if sensor_position == "front":
                in_angle_range = abs(ang) <= np.pi/6
            elif sensor_position == "left":
                in_angle_range = -np.pi/2 <= ang <= -np.pi/6
            elif sensor_position == "right":
                in_angle_range = np.pi/6 <= ang <= np.pi/2
            
            if (dist <= self.lidar_range and in_angle_range and dist > 0):
                detected.append({
                    'obstacle': hole, 
                    'distance': dist, 
                    'angle': ang, 
                    'relative_position': rot_vec,
                    'sensor': sensor_position,
                    'type': 'hole',
                    'confidence': 1.0
                })
                
        return detected

    def detect_with_all_cameras(self):
        if self.lidar_enabled: return []
        
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        
        detected = []
        
        front_angle = estimated_angle
        self.camera_front.detect_objects(estimated_position, front_angle, self.obstacles, self.holes)
        front_detections = self.convert_camera_to_avoidance_format(self.camera_front.detected_objects)
        detected.extend(front_detections)
        self.camera_detections = self.camera_front.detected_objects  
        
        left_angle = normalize_angle(estimated_angle - np.pi/3)  
        self.camera_left.detect_objects(estimated_position, left_angle, self.obstacles, self.holes)
        left_detections = self.convert_camera_to_avoidance_format(self.camera_left.detected_objects)
        detected.extend(left_detections)
        
        right_angle = normalize_angle(estimated_angle + np.pi/3)  
        self.camera_right.detect_objects(estimated_position, right_angle, self.obstacles, self.holes)
        right_detections = self.convert_camera_to_avoidance_format(self.camera_right.detected_objects)
        detected.extend(right_detections)
        
        hole_detected = self.detect_holes_with_ir()
        detected.extend(hole_detected)
        
        return detected
        
    def convert_camera_to_avoidance_format(self, camera_detections):
        avoidance_detections = []
        
        for detection in camera_detections:
            original_confidence = detection['confidence']
            confidence = original_confidence
            
            if detection['type'] == 'hole' and not self.lidar_enabled:
                confidence = min(1.0, confidence * self.camera_hole_confidence_boost)
            
            if confidence >= self.detection_threshold and detection.get('sprite_matched', False):
                avoidance_detections.append({
                    'obstacle': detection['obstacle'], 
                    'distance': detection['distance'],
                    'angle': detection['angle'], 
                    'relative_position': detection['relative_position'],
                    'confidence': confidence,  
                    'type': detection['type'],
                    'sensor': detection.get('sensor', 'front')
                })
            
        return avoidance_detections
    
    def update_filters(self, dt):
        gps_pos = self.gps.gps_positions[-1]
        gps_angle = self.angle + np.random.normal(0, 0.02)  
        measurement = np.array([gps_pos[0], gps_pos[1], gps_angle])
        
        control_input = np.array([self.current_acceleration, self.current_steering_angle])
        
        self.ekf.predict(dt, control_input)
        
        def measurement_function(state):
            return np.array([state[0], state[1], state[2]])  
        
        def measurement_jacobian(state):
            H = np.zeros((3, 4))
            H[0, 0] = 1.0  
            H[1, 1] = 1.0  
            H[2, 2] = 1.0  
            return H
        
        self.ekf.update(measurement, measurement_function, measurement_jacobian)
        
        process_noise_multiplier = 1.0
        if self.is_backing_up or self.is_adjusting_angle:
            process_noise_multiplier = 2.0
        process_noise_std = np.array([0.001, 0.001, 0.002, 0.005]) * np.sqrt(dt) * process_noise_multiplier
        
        self.pf.predict(dt, control_input, process_noise_std)
        self.pf.update(measurement, measurement_function)
        
        pf_error = np.linalg.norm(self.pf.state[:2] - self.position)
        if pf_error > 0.5:
            self.pf.constrain_particles(self.ekf.state[:2], max_distance=1.0)
        
        if pf_error > 3.0:
            self.pf.particles = np.tile(self.ekf.state, (self.pf.num_particles, 1)) + \
                                np.random.randn(self.pf.num_particles, len(self.ekf.state)) * 0.1
            self.pf.weights = np.ones(self.pf.num_particles) / self.pf.num_particles
            self.pf.state = self.ekf.state.copy()
        
        self.estimated_state = self.get_estimated_state()
        
    def calculate_obstacle_avoidance(self, detected, remembered=None):
        if not detected: 
            self.obstacle_passed = True
            return np.zeros(2)
        
        detection_threshold = self.detection_threshold
        
        filtered_detected = [d for d in detected if d.get('confidence', 1.0) >= detection_threshold]
        
        if not filtered_detected:
            self.obstacle_passed = True
            return np.zeros(2)
        
        front_obstacles = [obs for obs in filtered_detected 
                          if obs.get('sensor') in ['front', 'ir_front'] and abs(obs['angle']) < np.pi/3]
        
        side_obstacles = [obs for obs in filtered_detected 
                         if obs.get('sensor') in ['left', 'right', 'ir_left', 'ir_right']]
        
        bottom_obstacles = [obs for obs in filtered_detected
                           if obs.get('sensor') == 'ir_bottom']
        
        has_front_obstacles = len(front_obstacles) > 0
        has_only_side_obstacles = len(side_obstacles) > 0 and not has_front_obstacles
        
        if has_only_side_obstacles and not self.obstacle_passed:
            self.obstacle_passed = True
            self.is_returning_to_path = True
        
        if self.side_hole_detected and not self.side_hole_backup_phase:
            side_reaction_delay = 0.3  
            
            if self.simulation_time - self.side_hole_detected_time > side_reaction_delay:
                if self.passing_hole:
                    steer_direction = 1.0 if self.last_detected_side == "left" else -1.0
                    return np.array([steer_direction * 2.0, 1.0])  
                
                if self.hole_edge_detected:
                    return np.array([0, 0.5])  
                
                self.side_hole_backup_phase = True
                self.is_backing_up = True
                self.backup_start_time = self.simulation_time
                self.backup_duration = 0.8  
                return np.array([0, -3.0])  
        
        hole_front_obstacles = [obs for obs in front_obstacles if obs.get('type') == 'hole']
        if self.confirmed_hole_detection and hole_front_obstacles:
            closest_hole = min(hole_front_obstacles, key=lambda x: x['distance'])
            
            if closest_hole['distance'] < closest_hole['obstacle'].radius + 1.5:  
                if not self.is_backing_up and not self.is_adjusting_angle:
                    self.is_backing_up = True
                    self.backup_start_time = self.simulation_time
                    self.backup_duration = 1.0  
                
                if self.is_backing_up:
                    if self.simulation_time - self.backup_start_time > self.backup_duration:
                        self.is_backing_up = False
                        self.is_adjusting_angle = True
                        self.angle_adjustment_start_time = self.simulation_time
                        self.angle_adjustment_duration = 1.0  
                        
                        rel_pos = closest_hole['relative_position']
                        angle_amount = np.pi/4  
                        estimated_angle = self.get_estimated_angle()
                        if rel_pos[0] > 0:  
                            self.target_adjustment_angle = estimated_angle - angle_amount  
                        else:  
                            self.target_adjustment_angle = estimated_angle + angle_amount  
                        
                    return np.array([0, -3.0])  
                
                if self.is_adjusting_angle:
                    if self.simulation_time - self.angle_adjustment_start_time > self.angle_adjustment_duration:
                        self.is_adjusting_angle = False
                    
                    estimated_angle = self.get_estimated_angle()
                    angle_diff = normalize_angle_difference(self.target_adjustment_angle - estimated_angle)
                    return np.array([np.sign(angle_diff) * 3.0, 0.0])  
        
        human_front_obstacles = [obs for obs in front_obstacles if obs.get('type') == 'human']
        if human_front_obstacles:
            closest_human = min(human_front_obstacles, key=lambda x: x['distance'])
            critical_distance = 4.0
            
            if closest_human['distance'] < critical_distance and not self.is_backing_up and not self.is_adjusting_angle:
                self.is_backing_up = True
                self.backup_start_time = self.simulation_time
                self.backup_duration = 1.0  
        
        if self.is_backing_up:
            if self.simulation_time - self.backup_start_time > self.backup_duration:
                self.is_backing_up = False
                self.is_adjusting_angle = True
                self.angle_adjustment_start_time = self.simulation_time
                self.angle_adjustment_duration = 1.0  
                
                if front_obstacles:
                    closest_obstacle = min(front_obstacles, key=lambda x: x['distance'])
                    angle_amount = np.pi/4
                    estimated_angle = self.get_estimated_angle()
                    if closest_obstacle['relative_position'][0] > 0:  
                        self.target_adjustment_angle = estimated_angle - angle_amount  
                    else:  
                        self.target_adjustment_angle = estimated_angle + angle_amount  
                
                if self.side_hole_backup_phase:
                    self.side_hole_backup_phase = False
            
            return np.array([0, -5.0])  
        
        if self.is_adjusting_angle:
            if self.simulation_time - self.angle_adjustment_start_time > self.angle_adjustment_duration:
                self.is_adjusting_angle = False
            
            estimated_angle = self.get_estimated_angle()
            angle_diff = normalize_angle_difference(self.target_adjustment_angle - estimated_angle)
            return np.array([np.sign(angle_diff) * 3.0, 0.0])  
        
        return self.calculate_lidar_avoidance(filtered_detected)
    
    def calculate_lidar_avoidance(self, detected):
        total_avoid = np.zeros(2)
        
        for obs_info in detected:
            obs, dist = obs_info['obstacle'], obs_info['distance']
            rel_pos = obs_info['relative_position']
            obs_type = obs_info.get('type', 'obstacle')
            
            ext_prox = obs.radius + self.car_width * 0.5
            close_prox = obs.radius + self.car_width
            avoid_factor = 1.0
            
            if obs_type == 'hole':
                if not self.lidar_enabled and obs_info.get('sensor', '') == 'ir_front':
                    avoid_factor = self.camera_hole_avoid_factor  
                    ext_prox = obs.radius + self.car_width * 0.5 + 1.5  
                    close_prox = obs.radius + self.car_width + 1.5
                else:
                    avoid_factor = 3.0  
                    ext_prox = obs.radius + self.car_width * 0.3
                    close_prox = obs.radius + self.car_width
            
            if dist < ext_prox:
                avoid_mag = 15 * np.exp(-(dist / ext_prox)) * avoid_factor
                vert_offset = 1.5
                side_step = np.array([
                    -np.sign(rel_pos[1]) * avoid_mag,
                    vert_offset + np.sign(rel_pos[0]) * avoid_mag * 0.8
                ])
                total_avoid += side_step
            
            elif dist < close_prox:
                dist_ratio = dist / close_prox
                proj_factor = 2.0 * (1.0 - dist_ratio) ** 2
                vert_offset = 1.0
                side_step = np.array([
                    -np.sign(rel_pos[1]) * proj_factor * avoid_factor,
                    vert_offset + np.sign(rel_pos[0]) * proj_factor * avoid_factor * 0.6
                ])
                total_avoid += side_step
        
        max_avoid_mag = 8.0
        curr_mag = np.linalg.norm(total_avoid)
        if curr_mag > max_avoid_mag:
            total_avoid *= max_avoid_mag / curr_mag
        
        return total_avoid

    def update_position(self, dt=0.1):
        if self.current_waypoint_index >= len(self.waypoints): return False
        
        self.simulation_time += dt
        
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        estimated_speed = self.get_estimated_speed()
        
        curr_pt = np.array(self.waypoints[self.current_waypoint_index-1])
        target = np.array(self.waypoints[self.current_waypoint_index])
        next_pt = np.array(self.waypoints[min(self.current_waypoint_index+1, len(self.waypoints)-1)])
        
        self.camera_detections = self.camera_front.detect_objects(estimated_position, estimated_angle, self.obstacles, self.holes)
        
        if self.lidar_enabled:
            detected_obstacles = self.detect_obstacles_with_all_lidars()
            active_system = "LIDAR + IR Sensors"
        else:
            detected_obstacles = self.detect_with_all_cameras()
            active_system = "Camera + Enhanced IR Sensors"
        
        self.update_filters(dt)
        
        self.system_status = f"{active_system} Active for Avoidance"
        
        avoid_vec = self.calculate_obstacle_avoidance(detected_obstacles, [])
        
        direction = target - estimated_position
        distance = np.linalg.norm(direction)
        
        if distance < 1:
            self.current_waypoint_index += 1
            self.obstacle_passed = False  
            if self.current_waypoint_index >= len(self.waypoints): return False
            
            curr_pt = np.array(self.waypoints[self.current_waypoint_index-1])
            target = np.array(self.waypoints[self.current_waypoint_index])
            next_pt = np.array(self.waypoints[min(self.current_waypoint_index+1, len(self.waypoints)-1)])
            direction = target - estimated_position
            distance = np.linalg.norm(direction)
        
        curve = self.calculate_curvature(curr_pt, target, next_pt)
        max_safe_spd = self.calculate_speed_adjustment(curve)
        
        target_dir = direction / (distance + 1e-10)
        
        if self.is_backing_up or self.is_adjusting_angle:
            avoid_weight = 3.0
        elif self.is_returning_to_path:
            avoid_weight = 0.5
            if distance < 4.0:  
                self.is_returning_to_path = False
        else:
            avoid_weight = 2.0 if not self.lidar_enabled else 1.5
            
        avoid_vec *= avoid_weight
        
        adj_dir = target_dir + avoid_vec
        adj_dir /= (np.linalg.norm(adj_dir) + 1e-10)
        
        target_angle = np.arctan2(adj_dir[1], adj_dir[0])
        
        angle_difference = normalize_angle_difference(target_angle - estimated_angle)
        
        speed_factor = max(0.5, min(1.0, abs(estimated_speed) / (self.max_speed * 0.5)))
        max_allowed_steering_rate = self.max_steering_rate * (1.0 / speed_factor)
        
        max_angle_change = max_allowed_steering_rate * dt
        limited_angle_change = np.clip(angle_difference, -max_angle_change, max_angle_change)
        
        prev_angle = self.angle
        self.angle += limited_angle_change
        steering_rate = limited_angle_change / dt
        
        if not detected_obstacles:
            closest_dist = float('inf')
            front_obstacles_present = False
        else:
            closest_dist = min([obs['distance'] for obs in detected_obstacles])
            front_obstacles = [obs for obs in detected_obstacles 
                               if obs.get('sensor') in ['front', 'ir_front'] and abs(obs['angle']) < np.pi/3]
            front_obstacles_present = len(front_obstacles) > 0
        
        if self.is_backing_up:
            target_speed = -2.0
        elif self.is_adjusting_angle:
            target_speed = 1.0
        else:
            target_speed = max_safe_spd
        
        if front_obstacles_present:
            if closest_dist < self.car_width * 3.0:
                obstacle_speed_factor = max(0.3, closest_dist / (self.car_width * 6.0))
                target_speed *= obstacle_speed_factor
            
            if not self.lidar_enabled:
                hole_obstacles = [o for o in front_obstacles if o.get('type') == 'hole']
                if hole_obstacles:
                    closest_hole = min(hole_obstacles, key=lambda x: x['distance'])
                    if closest_hole['distance'] < 15.0:  
                        hole_factor = min(1.0, closest_hole['distance'] / 15.0)
                        target_speed *= max(0.3, hole_factor)
            
            if self.confirmed_hole_detection:
                target_speed *= 0.25  
            
            if self.side_hole_detected:
                if self.hole_fully_passed:
                    target_speed = min(target_speed, 2.0)
                elif self.hole_passing:
                    target_speed = min(target_speed, 1.0)
                elif self.hole_edge_detected:
                    target_speed = min(target_speed, 0.8)
                else:
                    target_speed = min(target_speed, 0.5)
        
        if front_obstacles_present:
            emergency_threshold = self.car_width * 1.5
            if closest_dist < emergency_threshold:
                if not self.is_backing_up and not self.is_adjusting_angle:
                    emergency_factor = max(0.1, closest_dist / (self.car_width * 3.0))
                    target_speed *= emergency_factor
                self.emergency_avoidance = True
            else:
                self.emergency_avoidance = False
        else:
            self.emergency_avoidance = False
        
        desired_acceleration = (target_speed - self.speed) / dt
        
        if desired_acceleration > 0:
            desired_acceleration = min(desired_acceleration, self.max_acceleration)
        else:
            desired_acceleration = max(desired_acceleration, -self.max_deceleration)
        
        max_acc_change = self.max_jerk * dt
        acc_change = np.clip(desired_acceleration - self.current_acceleration, 
                             -max_acc_change, max_acc_change)
        
        prev_acceleration = self.current_acceleration
        self.current_acceleration += acc_change
        
        drag_acceleration = -self.speed * self.speed * 0.01 * np.sign(self.speed)
        self.current_acceleration += drag_acceleration
        
        self.speed += self.current_acceleration * dt
        self.speed = max(-self.max_speed/2, min(self.max_speed, self.speed))  
        
        heading_vector = np.array([np.cos(self.angle), np.sin(self.angle)])
        
        lateral_slip = 0
        if abs(limited_angle_change) > 0.01 and abs(self.speed) > 2.0:
            slip_factor = min(0.2, abs(limited_angle_change) * abs(self.speed) / 10.0)
            lateral_slip = slip_factor
            
            perpendicular_vector = np.array([-heading_vector[1], heading_vector[0]])
            lateral_slip_vector = perpendicular_vector * slip_factor
            
            inertia_ratio = min(0.3, abs(self.speed) / self.max_speed)
            
            if self.speed < 0:  
                heading_vector = -heading_vector
            
            movement_direction = heading_vector * (1.0 - inertia_ratio) + lateral_slip_vector * inertia_ratio
            movement_direction /= np.linalg.norm(movement_direction)
        else:
            if self.speed < 0:  
                heading_vector = -heading_vector
            movement_direction = heading_vector
        
        self.position += movement_direction * abs(self.speed) * dt
        
        self.gps.update_position(self.position, self.angle)
        
        self.physics_history['time'].append(self.physics_history['time'][-1] + dt)
        self.physics_history['speed'].append(self.speed)
        self.physics_history['acceleration'].append(self.current_acceleration)
        self.physics_history['steering_rate'].append(steering_rate)
        self.physics_history['lateral_slip'].append(lateral_slip)
        
        self.current_steering_angle = steering_rate
        
        self._current_ax = None  
        
        return True

    def calculate_curvature(self, curr_pt, next_pt, next_next_pt):
        v1 = next_pt - curr_pt
        v2 = next_next_pt - next_pt
        
        angle = np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))
        cross_prod = np.cross(v1, v2)
        curve = abs(cross_prod) / (np.linalg.norm(v1) * np.linalg.norm(v2) * np.sin(angle + 1e-10) + 1e-10)
        return curve

    def calculate_speed_adjustment(self, curve):
        max_safe_curve = 0.2
        if curve > max_safe_curve:
            spd_red_factor = max(0.3, 1.0 - (curve / max_safe_curve))
            return self.max_speed * spd_red_factor
        return self.max_speed

    def get_car_shape(self):
        b_width, b_height = 4, 1.2
        r_width, r_height = 2.4, 0.8
        
        def transform(vertices):
            rot_matrix = create_rotation_matrix(self.angle)
            return np.dot(vertices, rot_matrix.T) + self.position
        
        body = transform([[-b_width/2, -b_height/2], [b_width/2, -b_height/2],
                        [b_width/2, b_height/2], [-b_width/2, b_height/2]])
        roof = transform([[-r_width/2, b_height/2], [r_width/2, b_height/2],
                        [r_width/2 - 0.8, b_height/2 + r_height],
                        [-r_width/2 + 0.8, b_height/2 + r_height]])
        return patches.Polygon(body, closed=True, facecolor='crimson'), patches.Polygon(roof, closed=True, facecolor='darkred')

    def toggle_lidar(self, event):
        if event.key == '1':
            self.lidar_enabled = not self.lidar_enabled
            status = "Enabled" if self.lidar_enabled else "Disabled"
            self.system_status = f"LIDAR {status}"
        elif event.key == '2':
            self.display_physics_info = not self.display_physics_info
        elif event.key == '3':
            self.display_memory = not self.display_memory
        elif event.key == '4':
            self.use_filter = "ekf" if self.use_filter == "pf" else "pf"
            self.system_status = f"{self.use_filter.upper()} Filter Selected"
            
    def draw_obstacle_boundaries(self, ax):
        for obs in self.obstacles:
            ax.add_patch(patches.Circle(obs.position, obs.radius, fill=False, 
                                       edgecolor='purple', linestyle='--', alpha=0.5))
        
        for hole in self.holes:
            ax.add_patch(patches.Circle(hole.position, hole.radius, fill=False, 
                                      edgecolor='red', linestyle='--', alpha=0.5))

    def draw_enhanced_ir_detections(self, ax):
        if self.lidar_enabled or not hasattr(self, 'ir_enhanced_detections'):
            return
            
        for detection in self.ir_enhanced_detections:
            hole = detection['obstacle']
            confidence = detection.get('confidence', 0.5)
            
            size = hole.radius * (0.7 + confidence * 0.5)
            alpha = 0.4 + confidence * 0.4
            
            ax.add_patch(patches.Circle(
                hole.position, 
                radius=size, 
                fill=False, 
                edgecolor='magenta', 
                linestyle='-', 
                linewidth=2,
                alpha=alpha
            ))
            
            ax.text(
                hole.position[0], 
                hole.position[1] + size + 1.0,
                f"IR Detect: {confidence:.2f}",
                color='magenta',
                fontsize=8,
                horizontalalignment='center',
                bbox=dict(facecolor='white', alpha=0.5)
            )

    def draw_ir_sensors(self, ax):
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        
        front_ir_dir = np.array([np.cos(estimated_angle), np.sin(estimated_angle)])
        front_ir_range = self.ir_sensor_front["range"]
        front_ir_end = estimated_position + front_ir_dir * front_ir_range
        
        if self.lidar_enabled:
            ir_color = 'magenta'
            ir_style = '--'
            ir_alpha = 0.5
        else:
            ir_color = 'magenta'
            ir_style = '-'
            ir_alpha = 0.8
            
        ax.add_line(lines.Line2D([estimated_position[0], front_ir_end[0]], 
                              [estimated_position[1], front_ir_end[1]], 
                              color=ir_color, alpha=ir_alpha, linestyle=ir_style))
        
        left_ir_dir = np.dot(create_rotation_matrix(estimated_angle), 
                          [np.cos(self.ir_sensor_left["angle"]), np.sin(self.ir_sensor_left["angle"])])
        left_ir_end = estimated_position + left_ir_dir * self.ir_sensor_left["range"]
        
        right_ir_dir = np.dot(create_rotation_matrix(estimated_angle), 
                           [np.cos(self.ir_sensor_right["angle"]), np.sin(self.ir_sensor_right["angle"])])
        right_ir_end = estimated_position + right_ir_dir * self.ir_sensor_right["range"]
        
        ax.add_line(lines.Line2D([estimated_position[0], left_ir_end[0]], 
                              [estimated_position[1], left_ir_end[1]], 
                              color='cyan', alpha=0.7, linestyle='--'))
        
        ax.add_line(lines.Line2D([estimated_position[0], right_ir_end[0]], 
                              [estimated_position[1], right_ir_end[1]], 
                              color='cyan', alpha=0.7, linestyle='--'))
        
        ax.plot(estimated_position[0], estimated_position[1], 'mo', markersize=4, alpha=0.7)

    def draw_physics_info(self, ax):
        phys_ax = ax.inset_axes([0.05, 0.65, 0.25, 0.3])
        phys_ax.set_facecolor((0.95, 0.95, 0.95))
        
        time_window = min(100, len(self.physics_history['time']))
        time_data = self.physics_history['time'][-time_window:]
        time_data = [t - time_data[0] for t in time_data]
        
        speed_data = self.physics_history['speed'][-time_window:]
        phys_ax.plot(time_data, speed_data, 'g-', label='Speed (m/s)', linewidth=2)
        
        acc_data = self.physics_history['acceleration'][-time_window:]
        phys_ax.plot(time_data, acc_data, 'r-', label='Acc (m/s²)', linewidth=1.5)
        
        steer_data = self.physics_history['steering_rate'][-time_window:]
        scaled_steer = [s * 3 for s in steer_data]
        phys_ax.plot(time_data, scaled_steer, 'b-', label='Steer (rad/s × 3)', linewidth=1.5)
        
        slip_data = self.physics_history['lateral_slip'][-time_window:]
        scaled_slip = [s * 5 for s in slip_data]
        phys_ax.plot(time_data, scaled_slip, 'y-', label='Slip × 5', linewidth=1.5)
        
        current_speed = self.speed
        current_acc = self.current_acceleration
        
        ekf_pos = self.ekf.state[:2]
        pf_pos = self.pf.state[:2]
        gps_pos = self.gps.gps_positions[-1]
        true_pos = self.position
        estimated_pos = self.get_estimated_position()
        
        ekf_error = np.linalg.norm(ekf_pos - true_pos)
        pf_error = np.linalg.norm(pf_pos - true_pos)
        gps_error = np.linalg.norm(gps_pos - true_pos)
        estimated_error = np.linalg.norm(estimated_pos - true_pos)
        
        filter_name = "EKF" if self.use_filter == "ekf" else "PF"
        mode_text = f"Mode: {'LIDAR' if self.lidar_enabled else 'Camera'} + {filter_name}"
        
        info_stats = ax.inset_axes([0.75, 0.65, 0.20, 0.30])
        info_stats.set_facecolor((0.95, 0.95, 0.95, 0.85))
        info_stats.set_xticks([])
        info_stats.set_yticks([])
        
        info_text = (
            f"Speed: {current_speed:.2f} m/s\n"
            f"Acc: {current_acc:.2f} m/s²\n"
            f"{mode_text}\n\n"
            f"True Pos: ({true_pos[0]:.1f}, {true_pos[1]:.1f})\n"
            f"EKF Pos: ({ekf_pos[0]:.1f}, {ekf_pos[1]:.1f})\n"
            f"PF Pos: ({pf_pos[0]:.1f}, {pf_pos[1]:.1f})\n"
            f"GPS Pos: ({gps_pos[0]:.1f}, {gps_pos[1]:.1f})\n\n"
            f"EKF Error: {ekf_error:.2f}m\n"
            f"PF Error: {pf_error:.2f}m\n"
            f"GPS Error: {gps_error:.2f}m\n"
            f"Est Error: {estimated_error:.2f}m"
        )
        
        info_stats.text(0.05, 0.95, info_text, transform=info_stats.transAxes,
                      fontsize=9, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
                      
        phys_ax.set_xticks([])
        phys_ax.set_title("Physics Data", fontsize=9)
        phys_ax.legend(loc='lower left', fontsize=7)
        info_stats.set_title("Filter Information", fontsize=9)
    
    def draw_estimated_position(self, ax):
        estimated_position = self.get_estimated_position()
        estimated_angle = self.get_estimated_angle()
        
        b_width, b_height = 4, 1.2
        r_width, r_height = 2.4, 0.8
        
        def transform(vertices):
            rot_matrix = create_rotation_matrix(estimated_angle)
            return np.dot(vertices, rot_matrix.T) + estimated_position
        
        body = transform([[-b_width/2, -b_height/2], [b_width/2, -b_height/2],
                        [b_width/2, b_height/2], [-b_width/2, b_height/2]])
        roof = transform([[-r_width/2, b_height/2], [r_width/2, b_height/2],
                        [r_width/2 - 0.8, b_height/2 + r_height],
                        [-r_width/2 + 0.8, b_height/2 + r_height]])
        
        body_patch = patches.Polygon(body, closed=True, facecolor='blue', alpha=0.5)
        roof_patch = patches.Polygon(roof, closed=True, facecolor='royalblue', alpha=0.5)
        
        ax.add_patch(body_patch)
        ax.add_patch(roof_patch)
        
        heading_vec = np.array([np.cos(estimated_angle), np.sin(estimated_angle)])
        
        ax.arrow(estimated_position[0], estimated_position[1], 
                heading_vec[0] * 5.0, heading_vec[1] * 5.0,
                head_width=0.8, head_length=1.2, fc='blue', ec='blue', alpha=0.5)
        
        ax.plot(estimated_position[0], estimated_position[1], 'bo', markersize=6)
        
        filter_name = "EKF" if self.use_filter == "ekf" else "PF"
        ax.text(estimated_position[0], estimated_position[1] + 3, 
               f"{filter_name} Estimate", color='blue', fontsize=10, 
               horizontalalignment='center',
               bbox=dict(facecolor='white', alpha=0.7))
        
    def run_simulation(self):
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.canvas.mpl_connect('key_press_event', self.toggle_lidar)
        
        while self.update_position(self.simulation_dt):
            self._current_ax = ax
            ax.clear()
            
            for wp in self.waypoints:
                ax.plot(wp[0], wp[1], 'bo', markersize=5)
            
            waypoints = np.array(self.waypoints)
            ax.plot(waypoints[:, 0], waypoints[:, 1], 'b--', alpha=0.3)
            
            for hole in self.holes:
                for shape in hole.get_hole_shape():
                    ax.add_patch(shape)
            
            for obs in self.obstacles:
                for shape in obs.get_human_shape():
                    if isinstance(shape, patches.Patch):
                        ax.add_patch(shape)
                    elif isinstance(shape, lines.Line2D):
                        ax.add_line(shape)
            
            self.draw_obstacle_boundaries(ax)
            self.draw_ir_sensors(ax)
            self.draw_enhanced_ir_detections(ax)
            
            estimated_position = self.get_estimated_position()
            estimated_angle = self.get_estimated_angle()
            
            if self.lidar_enabled:
                for angle in self.lidar_angles_front:
                    ray_dir = np.dot(create_rotation_matrix(estimated_angle), [np.cos(angle), np.sin(angle)])
                    ray_end = estimated_position + ray_dir * self.lidar_range
                    ax.add_line(lines.Line2D([estimated_position[0], ray_end[0]], 
                                          [estimated_position[1], ray_end[1]], 
                                          color='green', alpha=0.3, linestyle='--'))
                
                for angle in self.lidar_angles_left:
                    ray_dir = np.dot(create_rotation_matrix(estimated_angle), [np.cos(angle), np.sin(angle)])
                    ray_end = estimated_position + ray_dir * self.lidar_range
                    ax.add_line(lines.Line2D([estimated_position[0], ray_end[0]], 
                                          [estimated_position[1], ray_end[1]], 
                                          color='cyan', alpha=0.3, linestyle='--'))
                
                for angle in self.lidar_angles_right:
                    ray_dir = np.dot(create_rotation_matrix(estimated_angle), [np.cos(angle), np.sin(angle)])
                    ray_end = estimated_position + ray_dir * self.lidar_range
                    ax.add_line(lines.Line2D([estimated_position[0], ray_end[0]], 
                                          [estimated_position[1], ray_end[1]], 
                                          color='cyan', alpha=0.3, linestyle='--'))
            else:
                cam_fov_left = estimated_angle - self.camera_front.field_of_view/2
                cam_fov_right = estimated_angle + self.camera_front.field_of_view/2
                left_dir = np.array([np.cos(cam_fov_left), np.sin(cam_fov_left)])
                right_dir = np.array([np.cos(cam_fov_right), np.sin(cam_fov_right)])
                left_end = estimated_position + left_dir * self.camera_front.range
                right_end = estimated_position + right_dir * self.camera_front.range
                
                ax.add_line(lines.Line2D([estimated_position[0], left_end[0]], [estimated_position[1], left_end[1]], 
                                        color='orange', alpha=0.8, linestyle='-'))
                ax.add_line(lines.Line2D([estimated_position[0], right_end[0]], [estimated_position[1], right_end[1]], 
                                        color='orange', alpha=0.8, linestyle='-'))
                
                left_angle = normalize_angle(estimated_angle - np.pi/3)
                cam_fov_left = left_angle - self.camera_left.field_of_view/2
                cam_fov_right = left_angle + self.camera_left.field_of_view/2
                left_dir = np.array([np.cos(cam_fov_left), np.sin(cam_fov_left)])
                right_dir = np.array([np.cos(cam_fov_right), np.sin(cam_fov_right)])
                left_end = estimated_position + left_dir * self.camera_left.range
                right_end = estimated_position + right_dir * self.camera_left.range
                
                ax.add_line(lines.Line2D([estimated_position[0], left_end[0]], [estimated_position[1], left_end[1]], 
                                        color='yellow', alpha=0.6, linestyle='-'))
                ax.add_line(lines.Line2D([estimated_position[0], right_end[0]], [estimated_position[1], right_end[1]], 
                                        color='yellow', alpha=0.6, linestyle='-'))
                
                right_angle = normalize_angle(estimated_angle + np.pi/3)
                cam_fov_left = right_angle - self.camera_right.field_of_view/2
                cam_fov_right = right_angle + self.camera_right.field_of_view/2
                left_dir = np.array([np.cos(cam_fov_left), np.sin(cam_fov_left)])
                right_dir = np.array([np.cos(cam_fov_right), np.sin(cam_fov_right)])
                left_end = estimated_position + left_dir * self.camera_right.range
                right_end = estimated_position + right_dir * self.camera_right.range
                
                ax.add_line(lines.Line2D([estimated_position[0], left_end[0]], [estimated_position[1], left_end[1]], 
                                        color='yellow', alpha=0.6, linestyle='-'))
                ax.add_line(lines.Line2D([estimated_position[0], right_end[0]], [estimated_position[1], right_end[1]], 
                                        color='yellow', alpha=0.6, linestyle='-'))
                
                front_ir_fov = self.camera_front_ir_width
                front_ir_range = self.ir_sensor_front["range"]
                v_fov_left = estimated_angle - front_ir_fov/2
                v_fov_right = estimated_angle + front_ir_fov/2
                
                radius = min(front_ir_range, 15.0)
                arc = patches.Arc(estimated_position, 2*radius, 2*radius, 
                                theta1=v_fov_left*180/np.pi, theta2=v_fov_right*180/np.pi,
                                edgecolor='magenta', linestyle=':', alpha=0.3)
                ax.add_patch(arc)
            
            self.camera_front.render_camera_view(ax)
            
            if self.display_physics_info:
                self.draw_physics_info(ax)
            
            detection_text = ""
            
            ir_detections = self.detect_holes_with_ir()
            if ir_detections:
                detection_text += "IR Sensor Detections:\n"
                for ir_det in ir_detections:
                    sensor_type = ir_det.get('sensor', 'ir').replace('ir_', '')
                    confidence = ir_det.get('confidence', 1.0)
                    detection_text += f"IR ({sensor_type}): Hole detected, Dist: {ir_det['distance']:.2f}m, Conf: {confidence:.2f}\n"
                
                if self.confirmed_hole_detection:
                    detection_text += "\nCONFIRMED HOLE DETECTION: Front+Bottom IR match!\n"
                
                if self.side_hole_detected:
                    detection_text += "SIDE HOLE DETECTED: Side avoidance active\n"
                
                if self.hole_edge_detected:
                    detection_text += "HOLE EDGE DETECTED: Car is passing hole edge\n"
                
                if self.passing_hole:
                    detection_text += "PASSING HOLE: Car has detected hole edge and is navigating past\n"
                
                detection_text += "\n"
            
            for detection in self.camera_detections:
                detection_text += f"Front: {detection['type']}, Conf: {detection['confidence']:.2f}, Dist: {detection['distance']:.2f}m\n"
            
            if hasattr(self, 'camera_left') and hasattr(self.camera_left, 'detected_objects'):
                left_detections = [d for d in self.camera_left.detected_objects if d['confidence'] > 0.3]
                if left_detections:
                    detection_text += "\nLeft Camera:\n"
                    for detection in left_detections[:2]:  
                        detection_text += f"Left: {detection['type']}, Conf: {detection['confidence']:.2f}, Dist: {detection['distance']:.2f}m\n"
            
            if hasattr(self, 'camera_right') and hasattr(self.camera_right, 'detected_objects'):
                right_detections = [d for d in self.camera_right.detected_objects if d['confidence'] > 0.3]
                if right_detections:
                    detection_text += "\nRight Camera:\n"
                    for detection in right_detections[:2]:  
                        detection_text += f"Right: {detection['type']}, Conf: {detection['confidence']:.2f}, Dist: {detection['distance']:.2f}m\n"
            
            if detection_text:
                detection_box = ax.inset_axes([0.05, 0.05, 0.25, 0.30])
                detection_box.set_facecolor((0.95, 0.95, 0.95, 0.85))
                detection_box.set_xticks([])
                detection_box.set_yticks([])
                detection_box.text(0.05, 0.95, detection_text, transform=detection_box.transAxes, 
                                 fontsize=9, verticalalignment='top',
                                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                detection_box.set_title("Sensor Detections", fontsize=9)
            
            avoidance_status = ""
            if self.is_backing_up:
                if self.side_hole_backup_phase:
                    avoidance_status = " - SIDE HOLE BACKUP"
                else:
                    avoidance_status = " - BACKING UP"
                status_color = 'orange'
            elif self.is_adjusting_angle:
                avoidance_status = " - ADJUSTING ANGLE"
                status_color = 'yellow'
            elif self.is_returning_to_path:
                avoidance_status = " - RETURNING TO PATH"
                status_color = 'green'
            elif self.confirmed_hole_detection:
                avoidance_status = " - HOLE CONFIRMED"
                status_color = 'red'
            elif self.hole_edge_detected:
                avoidance_status = " - PASSING HOLE EDGE"
                status_color = 'orange'
            elif self.passing_hole:
                avoidance_status = " - NAVIGATING PAST HOLE"
                status_color = 'yellow'
            elif self.emergency_avoidance:
                avoidance_status = " - EMERGENCY MODE"
                status_color = 'red'
            else:
                status_color = 'lightskyblue' if self.lidar_enabled else 'lightcoral'
            
            filter_text = f" ({self.use_filter.upper()})"    
            ax.text(0.5, 0.95, self.system_status + filter_text + avoidance_status, 
                   transform=ax.transAxes, fontsize=12, 
                   horizontalalignment='center', verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor=status_color, alpha=0.8))
            
            ax.text(0.5, 0.02, 
                   "Press '1': toggle LIDAR | '2': physics display | '4': toggle EKF/PF", 
                   transform=ax.transAxes, fontsize=9, horizontalalignment='center', verticalalignment='bottom')
            
            actual_path = np.array(self.gps.true_positions)
            ax.plot(actual_path[:, 0], actual_path[:, 1], 'r-', label='Actual Path', linewidth=2)
            
            gps_path = np.array(self.gps.gps_positions)
            ax.plot(gps_path[:, 0], gps_path[:, 1], 'g--', label='GPS Path', linewidth=1.5)
            
            estimated_positions = []
            for i in range(len(self.gps.gps_positions)):
                if i < len(self.physics_history['time']):
                    if self.use_filter == "ekf":
                        estimated_positions.append([
                            self.ekf.state[0],
                            self.ekf.state[1]
                        ])
                    else:
                        estimated_positions.append([
                            self.pf.state[0],
                            self.pf.state[1]
                        ])
            
            if estimated_positions:
                estimated_path = np.array(estimated_positions)
                filter_name = "EKF" if self.use_filter == "ekf" else "PF"
                ax.plot(estimated_path[:, 0], estimated_path[:, 1], 'b--', 
                       label=f'{filter_name} Estimated Path', linewidth=2)
            
            body, roof = self.get_car_shape()
            ax.add_patch(body)
            ax.add_patch(roof)
            
            self.draw_estimated_position(ax)
            
            vel_arrow_length = abs(self.speed * 1.5)
            vel_dir = np.array([np.cos(self.angle), np.sin(self.angle)])
            if self.speed < 0:  
                vel_dir = -vel_dir
            vel_end = self.position + vel_dir * vel_arrow_length
            
            arrow_color = 'darkred' if self.speed < 0 else 'darkgreen'
            ax.arrow(self.position[0], self.position[1], 
                    vel_dir[0] * vel_arrow_length, vel_dir[1] * vel_arrow_length,
                    head_width=0.8, head_length=1.2, fc=arrow_color, ec=arrow_color, alpha=0.7)
            
            ax.set_xlim(-50, 50)
            ax.set_ylim(-30, 30)
            ax.set_title("Car Simulation with Filter-Based Control")
            ax.legend(loc='upper right')
            
            plt.pause(0.05)
        
        plt.show()

if __name__ == "__main__":
    waypoints = [[40 * np.cos(2 * np.pi * i / 9), 20 * np.sin(2 * np.pi * i / 9)] for i in range(9)]
    
    wp6 = waypoints[6]
    wp7 = waypoints[7]
    
    slope_dir = np.array(wp7) - np.array(wp6)
    slope_length = np.linalg.norm(slope_dir)
    normalized_slope_dir = slope_dir / slope_length
    
    slope_up_pos = np.array(wp6) + normalized_slope_dir * (slope_length * 0.33)
    perpendicular_dir = np.array([-normalized_slope_dir[1], normalized_slope_dir[0]])
    slope_up_pos = slope_up_pos + perpendicular_dir * 8  
    
    slope_down_pos = np.array(wp6) + normalized_slope_dir * (slope_length * 0.66)
    slope_down_pos = slope_down_pos + perpendicular_dir * 4  
    
    waypoints.insert(7, slope_up_pos.tolist())
    waypoints.insert(8, slope_down_pos.tolist())
    
    sim = CarSimulation(waypoints, use_filter="ekf")
    
    sim.run_simulation()