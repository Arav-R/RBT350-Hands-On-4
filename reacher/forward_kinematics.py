import math
import numpy as np
import copy

HIP_OFFSET = 0.0335
UPPER_LEG_OFFSET = 0.10 # length of link 1
LOWER_LEG_OFFSET = 0.13 # length of link 2

def rotation_matrix(axis, angle):
  """
  Create a 3x3 rotation matrix which rotates about a specific axis

  Args:
    axis:  Array.  Unit vector in the direction of the axis of rotation
    angle: Number. The amount to rotate about the axis in radians

  Returns:
    3x3 rotation matrix as a numpy array
  """
  x, y, z = np.asarray(axis, dtype=float).reshape(3)

  cos = math.cos(angle)
  sin = math.sin(angle)
  t = 1 - cos

  rot_mat = np.array([
    [t*x*x + cos,   t*x*y - sin*z, t*x*z + sin*y],
    [t*x*y + sin*z, t*y*y + cos,   t*y*z - sin*x],
    [t*x*z - sin*y, t*y*z + sin*x, t*z*z + cos]
  ])

  return rot_mat

def homogenous_transformation_matrix(axis, angle, v_A):
  """
  Create a 4x4 transformation matrix which transforms from frame A to frame B

  Args:
    axis:  Array.  Unit vector in the direction of the axis of rotation
    angle: Number. The amount to rotate about the axis in radians
    v_A:   Vector. The vector translation from A to B defined in frame A

  Returns:
    4x4 transformation matrix as a numpy array
  """

  rot_mat = rotation_matrix(axis, angle)
  translation = np.asarray(v_A).reshape(3, 1)

  T = np.block([
    [rot_mat, translation],
    [0, 0, 0, 1]
  ])

  return T

def fk_hip(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the hip
  frame given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the hip frame in the base frame
  """

  hip_angle = joint_angles[0]

  return homogenous_transformation_matrix(
    [0, 0, 1], hip_angle, [0, 0, 0]
  )


def fk_shoulder(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the shoulder
  joint given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the shoulder frame in the base frame
  """

  # remove these lines when you write your solution
  default_sphere_location = np.array([[0.0, -HIP_OFFSET, 0]])
  shoulder_frame = np.block(
    [[rotation_matrix([0, 1, 0], joint_angles[1]), default_sphere_location.T],
     [0, 0, 0, 1]])

  shoulder_frame = fk_hip(joint_angles) @ shoulder_frame
  return shoulder_frame

def fk_elbow(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the elbow
  joint given the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the elbow frame in the base frame
  """

  # remove these lines when you write your solution
  default_sphere_location = np.array([[0, 0, UPPER_LEG_OFFSET]])
  elbow_frame = np.block(
    [[rotation_matrix([0, 1, 0], joint_angles[2]), default_sphere_location.T],
     [0, 0, 0, 1]])

  elbow_frame = fk_shoulder(joint_angles) @ elbow_frame
  return elbow_frame


def fk_foot(joint_angles):
  """
  Use forward kinematics equations to calculate the xyz coordinates of the foot given 
  the joint angles of the robot

  Args:
    joint_angles: numpy array of 3 elements stored in the order [hip_angle, shoulder_angle, 
                  elbow_angle]. Angles are in radians
  Returns:
    4x4 matrix representing the pose of the end effector frame in the base frame
  """

  # remove these lines when you write your solution
  default_sphere_location = np.array([[0, 0, LOWER_LEG_OFFSET]])
  end_effector_frame = np.block(
    [[np.eye(3), default_sphere_location.T],
     [0, 0, 0, 1]])

  end_effector_frame = fk_elbow(joint_angles) @ end_effector_frame
  return end_effector_frame