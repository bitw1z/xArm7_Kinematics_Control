import time
import numpy as np 
from xarm7_lib import Robot 
from scipy.spatial.transform import Rotation , Slerp

COLOR = "green"

class Robot_Computator():
    def __init__(self): 
        self.x_arm_kinematic_params = [(0, 0, 0.267, 0), 
                                       (0, -np.pi/2, 0, 0), 
                                       (0, np.pi/2, 0.293, 0), 
                                       (0.0525, np.pi/2, 0, 0),
                                       (0.0775, np.pi/2, 0.3425, 0), 
                                       (0, np.pi/2, 0, 0), 
                                       (0.076, -np.pi/2, 0.269, 0)] 
        self.DoF = 7
        self.transform = []
        self.H_ee_tip = None
        self.plane = None
        self.p1_pose = None
        self.p2_pose = None
        self.p5_pose = None
        self.p1_q = None
    
    def _rotation_matrix_x(self, theta):
        return np.array([[1, 0, 0, 0], 
                         [0, np.cos(theta), -np.sin(theta), 0], 
                         [0, np.sin(theta), np.cos(theta), 0], 
                         [0, 0, 0, 1]])
        
    def _rotation_matrix_z(self, theta):
        return np.array([[np.cos(theta), -np.sin(theta), 0, 0], 
                         [np.sin(theta), np.cos(theta), 0, 0], 
                         [0, 0, 1, 0], 
                         [0, 0, 0, 1]])
        
    def _translation_matrix_x(self, d): 
        return np.array([[1, 0, 0, d], 
                         [0, 1, 0, 0], 
                         [0, 0, 1, 0], 
                         [0, 0, 0, 1]])
        
    def _translation_matrix_z(self, d): 
        return np.array([[1, 0, 0, 0], 
                         [0, 1, 0, 0], 
                         [0, 0, 1, d], 
                         [0, 0, 0, 1]])
        
    def _modified_dh_params(self, a, alpha, d, theta): 
        rot_x = self._rotation_matrix_x(alpha)
        trans_x = self._translation_matrix_x(a) 
        rot_z = self._rotation_matrix_z(theta)
        trans_z = self._translation_matrix_z(d) 
        return rot_x @ trans_x @ rot_z @ trans_z 
        
    def forward_kinematics(self, configuration):
        self.transform = []
        a, alpha, d, _ = self.x_arm_kinematic_params[0]
        result = self._modified_dh_params(a, alpha, d, configuration[0]) # T_0_1 
        self.transform.append(result)
        
        for i in range(1, self.DoF): 
            a, alpha, d, _ = self.x_arm_kinematic_params[i]
            next = self._modified_dh_params(a, alpha, d, configuration[i]) # T_i_i+1 
            result = result @ next
            self.transform.append(result)
        
        return result

    def jacobian(self, configuration):
        self.forward_kinematics(configuration) 
        
        ee_pose = self.transform[-1][:3, 3]
        result = np.zeros((6, self.DoF))
        axis_local = np.array([0, 0, 1])
        
        for i in range(self.DoF):
            current_pose = self.transform[i][:3, 3]
            r_vec = ee_pose - current_pose 
            rotation = self.transform[i][:3, :3]
            
            angular_base = rotation @ axis_local
            linear_vec = np.cross(angular_base, r_vec) 
            
            result[:3, i] = linear_vec 
            result[3:, i] = angular_base
            
        return result # 6 by 7 jacobian matrix

    def inverse_kinematics(self, q_current, desired_ee_pose): 
        iterations = 50
        learning_rate = 0.05
        tolerance = 1e-5
        
        desired_pos = desired_ee_pose[:3, 3] 
        desired_rot = desired_ee_pose[:3, :3]
        I6 = np.eye(6)

        desired_rot_T = desired_rot.T
        
        for _ in range(iterations): 
            current_pose = self.forward_kinematics(q_current) # 4 by 4 matrix 
            curr_pos = current_pose[:3, 3]
            curr_rot = current_pose[:3, :3]
            
            pos_error = curr_pos - desired_pos 
            rot_diff = curr_rot @ desired_rot.T
            rot_error = Rotation.from_matrix(rot_diff).as_rotvec()
            
            
            error = np.concatenate((pos_error, rot_error))

            if np.linalg.norm(error) < tolerance:
                return q_current
            
            # gradient = self.jacobian(q_current).T @ error
            # q_current = q_current - learning_rate * gradient
            J = self.jacobian(q_current)
            dq = J.T @ np.linalg.solve(J @ J.T + ((1e-3)**2) * I6, error)
            q_current = q_current - dq
        
        return q_current

    def find_plane(self, detector, color):
        # step 3 of MILESTONE 2 
        import time
        start = time.time()
        points = []
        while True:
            state = detector.query(color)
            if state is not None: 
                x1, x2 = state[0], state[1]
                points.append(x1)
                points.append(x2)

            if len(points) > 1000: 
                break

            end = time.time()
            if int(end - start) > 20: # sweep 2 seconds 
                break 

            time.sleep(0.01)
        
        print("num points in plane", len(points))
        points = np.array(points)

        centroid = np.mean(points, axis=0)
        points = points - centroid 

        __, singular_values, vh = np.linalg.svd(points)
        normal = vh[-1]

        d = -np.dot(normal, centroid)

        a, b, c = normal 
        detector.draw_plane(np.array([a, b, c, d]))

        return a,b,c,d

    # returns the transform from end effector to light saber tip all in the robot base frame
    # runs the camera detection and does the rest of the math for that
    def find_ee_tip_transform(self, robot, detector, color = "green"):
        #def select_farthest_point(robot, robot_computator):
        state = detector.query(color)
        while state is None:
            state = detector.query(color)
    
        x1, x2 = state[0], state[1]

        current_q = robot.joint_values
        self.forward_kinematics(current_q)
        ee_position = self.transform[-1][:3, 3]
        ee_rotation = self.transform[-1][:3, :3]

        x1_dist = np.linalg.norm((x1 - ee_position))
        x2_dist = np.linalg.norm((x2 - ee_position))

        if x1_dist > x2_dist: 
            hilt_pos = x2
            tip_pos = x1
        else: 
            hilt_pos = x1
            tip_pos = x2 

        x, y, z = tip_pos

        hilt_to_tip = tip_pos - hilt_pos
        ls_z = hilt_to_tip / np.linalg.norm(hilt_to_tip)

        ls_ref_y = ee_rotation[:3,1]
        ls_y = ls_ref_y - (np.dot(ls_ref_y, ls_z)/(np.linalg.norm(ls_z)**2)) * ls_z
        ls_y = ls_y / np.linalg.norm(ls_y)

        ls_x = np.cross(ls_y,ls_z)

        H_base_tip = np.array([[ls_x[0], ls_y[0], ls_z[0], x], 
                             [ls_x[1], ls_y[1], ls_z[1], y],
                             [ls_x[2], ls_y[2], ls_z[2], z],
                             [0, 0, 0, 1]]) 

        H_base_ee_inv = np.linalg.inv(self.transform[-1])
        H_ee_tip = H_base_ee_inv @ H_base_tip

        return H_ee_tip, H_base_tip

    def slerp(self, r0, r1, num_steps):
        q0 = Rotation.from_matrix(r0).as_quat()
        q0 = q0 / np.linalg.norm(q0)

        q1 = Rotation.from_matrix(r1).as_quat()
        q1 = q1 / np.linalg.norm(q1)

        dot = np.dot(q0, q1)

        theta = np.arccos(np.clip(dot, -1, 1))

        rotation_array = []
        for i in range(num_steps):
            t = i/(num_steps-1)
            first = np.sin((1-t)*theta) / np.sin(theta) * q0
            second = np.sin(t*theta) / np.sin(theta) * q1
            rot = first + second
            rotation_array.append(rot)


        for i in range(num_steps):
            q = rotation_array[i]
            rotation_array[i] = Rotation.from_quat(q).as_matrix()

        return rotation_array

    # this gives a ramped trajectory in 
    def ramped_trajectory(self,robot, robot_computator, goal_pose, color):
        current_q = robot.joint_values
        self.forward_kinematics(current_q)
        ee_position = self.transform[-1][:3, 3]
        ee_rotation = self.transform[-1][:3, :3]

        # find tip to ee transform
        H_ee_tip = robot_computator.H_ee_tip
        H_base_tip = self.transform[-1] @ H_ee_tip
        H_tip_ee = np.linalg.inv(H_ee_tip)
        
        tip_start_position = H_base_tip[:3, 3]
        tip_start_rotation = H_base_tip[:3, :3]

        goal_position = goal_pose[:3, 3]

        step_dist = 0.001
        distance = np.linalg.norm(goal_position-tip_start_position)

        num_steps = int(distance / step_dist)
        num_steps = max(num_steps, 250)

        linear_traj = np.linspace(tip_start_position, goal_position, num_steps)

        goal_rot = goal_pose[:3, :3]
        rotation_traj = np.array(self.slerp(tip_start_rotation, goal_rot, num_steps))

        full_trajectory = []

        # command the positions
        for i in range(num_steps):
            desired_tip_pose = np.eye(4)
            desired_tip_pose[:3,:3] = rotation_traj[i]
            desired_tip_pose[:3,3] = linear_traj[i]

            R_ee_tip = H_ee_tip[:3, :3]
            R_base_ee = desired_tip_pose[:3,:3] @ R_ee_tip.T 

            t_ee_tip = H_ee_tip[:3, 3]
            p_base_ee = desired_tip_pose[:3, 3] - R_base_ee @ t_ee_tip  
            
            desired_ee_pose = np.eye(4)
            desired_ee_pose[:3, :3] = R_base_ee
            desired_ee_pose[:3, 3] = p_base_ee

            q_current = robot.joint_values
            q = robot_computator.inverse_kinematics(q_current, desired_ee_pose)

            full_trajectory.append(q)

        waits = np.ones(num_steps)
        min_time = 0.01
        waits = waits * min_time
        ramp_steps = num_steps // 5
        for i in range(ramp_steps):
            waits[i] = -(4*min_time)*(i / (ramp_steps-1)) + min_time*5
        for i in range(ramp_steps):
            waits[-(i+1)] = -(4*min_time)*(i / (ramp_steps-1)) + min_time*5
        
        for i in range(num_steps):
            target_wait = waits[i]
            q = full_trajectory[i]
            robot.servo_joints(q, velocities=[1, 1, 1, 1, 1, 1, 1])
            time.sleep(target_wait)

    def project_onto_plane(self, point, normal, d):
        point = np.asarray(point, dtype=float)
        normal = np.asarray(normal, dtype=float)
        
        norm_sq = np.dot(normal, normal)
        if norm_sq == 0:
            raise ValueError("The plane normal must be nonzero.")

        return point - ((np.dot(normal, point) + d) / norm_sq) * normal

def task1(robot, robot_computator):
    # Task 1 
    input("Enter to continue task1")
    robot.grip(1.0)
    robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0]) # home pose
    q_current = robot.joint_values
    start_pose = robot_computator.forward_kinematics(q_current)[:3, 3]

    # pre grasp pose
    saved_pose_q = np.array([0.027495, 0.226465, 0.070983, 0.349805, 0.038457, 0.141063, 0.033092])
    robot.set_joint_targets(saved_pose_q)

    #modify pre grasp pose to fit work station camera
    q_current = robot.joint_values 
    current_pose = robot_computator.forward_kinematics(q_current)
    pre_grasp_H = current_pose.copy()
    pre_grasp_H[0,3] += 0.1 # move 10cm forward on the x axis
    pre_grasp_q = robot_computator.inverse_kinematics(q_current, pre_grasp_H)        
    robot.set_joint_targets(pre_grasp_q)

    # move downards to grab lightsaber
    q_current = robot.joint_values 
    current_pose = robot_computator.forward_kinematics(q_current)
    desired_ee_pose = current_pose.copy()
    desired_ee_pose[2,3] -= 0.02
    desired_q = robot_computator.inverse_kinematics(q_current, desired_ee_pose)        
    robot.set_joint_targets(desired_q)

    robot.grip(0.24, speed=0.2)

    # move up to put lightsaber in camera's vision
    post_grasp_H = current_pose.copy()
    post_grasp_H[2,3] += 0.3
    q_current = robot.joint_values 
    post_grasp_q = robot_computator.inverse_kinematics(q_current, post_grasp_H)        
    robot.set_joint_targets(post_grasp_q)

def task2(robot, robot_computator, detector):
    # find end effector to tip transform
    H_ee_tip, H_base_tip = robot_computator.find_ee_tip_transform(robot, detector, COLOR)
    robot_computator.H_ee_tip = H_ee_tip


    # move to home pose to make space for plane lightsaber
    robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0])
    input("Enter to find plane")
    a,b,c,d = robot_computator.find_plane(detector, "red")
    # saved plane for testing
    # a, b, c, d = 0.9162380139628242, -0.033182308888383534, 0.3992578567120446, -0.6641220179810027
    robot_computator.plane = [a, b, c, d]

def task3(robot, robot_computator, detector):
    for i in range(2):
        # move to home to make space for plane lightsaber
        robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0])

        if i == 0:
            a,b,c,d = robot_computator.plane
        else:
            input("Press enter to find 2nd plane")
            a,b,c,d = robot_computator.find_plane(detector, "red")

        # midpoint of the workspace
        # project this point onto planes to find safe plane point
        safe_point = np.array([0.38951388, -0.00207761, 0.1317713]) 
        normal = np.array([a, b, c])
        plane_ctr_pt = robot_computator.project_onto_plane(safe_point, normal, d)

        # find two point on the plane near the safe point
        plane_distance = 0.03
        vec_on_plane = np.array([-b, a, 0])
        vec_on_plane = vec_on_plane / np.linalg.norm(vec_on_plane)
        v1 = vec_on_plane * plane_distance
        v2 = vec_on_plane * (-plane_distance)
        
        p1 = plane_ctr_pt + v1 
        p2 = plane_ctr_pt + v2 
        
        current_pose = robot_computator.forward_kinematics(robot.joint_values)
        current_rot = current_pose[:3, :3]
        p1_pose = np.eye(4)
        p1_pose[:3, :3] = current_rot
        p1_pose[:3, 3] = p1 
        p1_q = robot_computator.inverse_kinematics(robot.joint_values, p1_pose)

        p2_pose = np.eye(4)
        p2_pose[:3, :3] = current_rot
        p2_pose[:3, 3] = p2 
        p2_q = robot_computator.inverse_kinematics(robot.joint_values, p2_pose)


        # calculate rotation for minimum end effector motion
        # light saber z axis points at the first plane point
        current_q = robot.joint_values
        robot_computator.forward_kinematics(current_q)
        ee_position = robot_computator.transform[-1][:3, 3]
        ee_rotation = robot_computator.transform[-1][:3, :3]
        current_pose = robot_computator.forward_kinematics(current_q)
        z_axis = p1_pose[:3,3] - current_pose[:3,3]

        H_base_tip = current_pose @ robot_computator.H_ee_tip
        p1_pose[:3,:3] = H_base_tip[:3,:3]
        p2_pose[:3,:3] = H_base_tip[:3,:3]

        ls_z = z_axis / np.linalg.norm(z_axis)
        ls_ref_y = ee_rotation[:3,1]
        ls_y = ls_ref_y - (np.dot(ls_ref_y, ls_z)/(np.linalg.norm(ls_z)**2)) * ls_z
        ls_y = ls_y / np.linalg.norm(ls_y)
        ls_x = np.cross(ls_y,ls_z)

        p1_x, p1_y, p1_z = p1_pose[:3,3]
        p1_pose = np.array([[ls_x[0], ls_y[0], ls_z[0], p1_x], 
                            [ls_x[1], ls_y[1], ls_z[1], p1_y],
                            [ls_x[2], ls_y[2], ls_z[2], p1_z],
                            [0, 0, 0, 1]]) 

        p2_x, p2_y, p2_z = p2_pose[:3,3]
        p2_pose = np.array([[ls_x[0], ls_y[0], ls_z[0], p2_x], 
                            [ls_x[1], ls_y[1], ls_z[1], p2_y],
                            [ls_x[2], ls_y[2], ls_z[2], p2_z],
                            [0, 0, 0, 1]]) 

        # move between two points on the plane
        robot_computator.ramped_trajectory(robot, robot_computator, p1_pose, COLOR)
        robot_computator.p1_q = robot.joint_values
        robot_computator.ramped_trajectory(robot, robot_computator, p2_pose, COLOR)
        robot_computator.ramped_trajectory(robot, robot_computator, p1_pose, COLOR)

        robot_computator.p1_pose = p1_pose
        robot_computator.p2_pose = p2_pose

def task4(robot, robot_computator):
    def Rz(degrees):
        theta = np.deg2rad(degrees)
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s, 0],
                            [s, c, 0],
                            [0, 0, 1]])

    def Ry(degrees):
            theta = np.deg2rad(degrees)
            c, s = np.cos(theta), np.sin(theta)
            return np.array([[c, 0, s],
                                [0, 1, 0],
                                [-s, 0, c]])

    def Rx(degrees):
                theta = np.deg2rad(degrees)
                c, s = np.cos(theta), np.sin(theta)
                return np.array([[1, 0, 0],
                                    [0, c, -s],
                                    [0, s, c]])

    # safe pose for consistent rotation around the lightsaber z axis    
    z_axis_safe_pose = np.array([[-0.07540962, -0.0579104 ,  0.99546963,  0.79557285],
                                [-0.00469454, -0.9982805 , -0.05842954 ,-0.01112541],
                                [ 0.99714159, -0.00907942 , 0.07500809,  0.25786897],
                                [ 0.0,          0.,          0.,          1.        ]])

    

    rotated1 = z_axis_safe_pose.copy()
    rotated1[:3,:3] = rotated1[:3,:3] @ Rz(25) # CCW 25 degrees     

    # use set joint targets to avoid inverse kinematic issues while moving to safe z axis pose 
    # same light saber position as z axis safe pose but hard coded joint configuration   
    robot.set_joint_targets([-0.278703, -0.000128, 0.245481, 1.107154, 0.01311, 0.97574, -0.071313])
   
    # rotate around light saber z axis
    robot_computator.ramped_trajectory(robot, robot_computator, rotated1, COLOR)
    print("after rotated1")

    # go back to pre rotation positon
    robot_computator.ramped_trajectory(robot, robot_computator, z_axis_safe_pose, COLOR)
    print("after z pose 2")

    # coded safe xy pose 
    safe_xy_pose = np.array([[-0.04110018, -0.09481138,  0.99464646,  0.74742581],
                            [-0.07931964, -0.99203614, -0.09784016, -0.07733102],
                            [ 0.99600159, -0.08291625 , 0.03325246,  0.23922374],
                            [ 0.         , 0.         , 0.        ,  1.        ]])
    
    xy_rotation_left = safe_xy_pose.copy()
    xy_rotation_right = safe_xy_pose.copy()
    theta_right = 15
    theta_left = 15
    xy_rotation_right[:3,:3] = xy_rotation_right[:3,:3] @ Rx(-theta_right) @ Ry(-theta_right)
    xy_rotation_left[:3,:3] = xy_rotation_left[:3,:3] @ Rx(theta_left) @ Ry(theta_left)

    robot_computator.ramped_trajectory(robot, robot_computator, safe_xy_pose, COLOR)
    print("after xy safe pose motion")

    robot_computator.ramped_trajectory(robot, robot_computator, xy_rotation_right, COLOR)
    print("after xy rotation right")

    robot_computator.ramped_trajectory(robot, robot_computator, xy_rotation_left, COLOR)
    print("after xy rotation left")

    
def task5(robot, robot_computator):
    # transform for light saber frame stab motion
    transform_by_z = np.array([[1, 0, 0, 0],
                                [0, 1, 0, 0], 
                                [0, 0, 1, 0.1],
                                [0, 0, 0, 1]])

    # calculate both stab poses for the light saber
    p4_pose = robot_computator.p1_pose @ transform_by_z 
    p5_pose = robot_computator.p2_pose @ transform_by_z

    p1_q = robot_computator.inverse_kinematics(robot.joint_values, robot_computator.p1_pose)
    robot.set_joint_targets([0,0,0,0,0,0,0])
    robot.set_joint_targets(robot_computator.p1_q)

    robot_computator.ramped_trajectory(robot, robot_computator, p4_pose, COLOR)
    robot.set_joint_targets(robot_computator.p1_q)

    robot_computator.ramped_trajectory(robot, robot_computator, robot_computator.p2_pose, COLOR)
    robot_computator.ramped_trajectory(robot, robot_computator, p5_pose, COLOR)
    robot_computator.ramped_trajectory(robot, robot_computator, robot_computator.p2_pose, COLOR)

    robot_computator.p5_pose = p5_pose

def task6(robot, robot_computator, detector): 
    # find the midpoint for the TA's lightsaber
    def two_pts_average(detector):
            state = detector.query("red")
            while state is None:
                state = detector.query("red")
        
            x1, x2 = state[0], state[1]
            average = (x1 + x2) / 2
            return average
        
    for i in range(2):
        input("Task 6: Enter to continue to parry") 
        avg_pts = two_pts_average(detector)

        #transform from lightsaber middle to tip
        mid_to_tip = np.array([[1, 0, 0, 0],
                            [0, 1, 0, 0],
                            [0, 0, 1, 0.1],
                            [0, 0, 0, 1]])
        avg_H = np.eye(4)
        avg_H[:3, :3] = robot_computator.p5_pose[:3, :3]
  
        # find the vector from current lightsaber mid point to TA midpoint
        # calculate pose that touches TA lighsaber without moving too far through it
        current_midpoint = robot_computator.p5_pose @ np.linalg.inv(mid_to_tip)
        direction = avg_pts - current_midpoint[:3, 3]
        direction = direction / np.linalg.norm(direction)
        # stop 3 cm away from TA lightsaber
        reduced_xyz = avg_pts - 0.03 * direction
        avg_H[:3, 3] = reduced_xyz
        parry_pose = avg_H @ mid_to_tip
        ee_parry_pose = parry_pose @ np.linalg.inv(robot_computator.H_ee_tip)
        parry_q = robot_computator.inverse_kinematics(robot.joint_values, ee_parry_pose)

        robot.set_joint_targets(parry_q)


        # robot_computator.ramped_trajectory(robot, robot_computator, parry_pose, COLOR)

def task7(robot):
    # hard coded flourish joint values
    star_qs =[[ 3.420695,  0.092704, -3.467123,  0.461061, -0.102873,  0.507527, -0.217582],
              [ 3.418768,  0.411513, -3.543923,  0.396854, -0.10307,  -0.016176,  0.026743],
              [ 3.418699, -0.258737, -3.580434,  0.571845, -0.103049,  0.152892,  0.269965],
              [ 3.423519,  0.040338, -3.306879,  0.548373, -0.285328, -0.156949, -0.238315],
              [ 3.416309,  0.040336, -3.733078,  0.5463,   -0.28351,  -0.156932,  0.682476], 
              [ 3.420695,  0.092704, -3.467123,  0.461061, -0.102873,  0.507527, -0.217582]]

    # interpolation between each joint value for smooth motion
    q_stream = np.array([star_qs[0]])
    for i in range(len(star_qs)-1):
        qs = np.linspace(star_qs[i], star_qs[i+1], 100)
        q_stream = np.concatenate((q_stream, qs))
    
    input("Task 7: Enter to continue flourish")
    robot.set_joint_targets(star_qs[0])
    for joint in q_stream: 
        robot.servo_joints(joint)
        time.sleep(0.01) # 100Hz
 
def main(): 
    from xarm7_lib import Robot
    from libcapstone import LightsaberDetector 

    robot_computator = Robot_Computator() 
    detector = LightsaberDetector()
    
    with Robot() as robot:
        robot.register_visualizer(detector)
        
        print("task 1")
        task1(robot, robot_computator)
        print("task 2")
        task2(robot, robot_computator, detector)
        print("task 3")
        task3(robot, robot_computator, detector)
        print("task 4")
        task4(robot, robot_computator)
        print("task 5")
        task5(robot, robot_computator)
        print("task 6")
        task6(robot, robot_computator, detector)
        print("task 7")
        task7(robot)

        # end at home pose
        robot.set_joint_targets([0,0,0,0,0,0,0])

if __name__ == "__main__":
    main()

