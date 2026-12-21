import numpy as np
import math

R_BODY_OPTICAL = np.array([[0, 0, 1],
                          [-1, 0, 0],
                          [0, -1, 0]])

def bearing_elevation(p_body) -> tuple[float, float]:
    x, y, z = p_body
    
    if x == 0 and y == 0 and z == 0:
        raise ValueError("[bearing_elevation]: p_body cant be zero vector")
    
    dist = math.hypot(p_body[0], p_body[1])
    bearing = math.atan2(p_body[1], p_body[0])
    elevation = math.atan2(p_body[2], dist)
    return (bearing, elevation)

def transform_points(T, points) -> np.ndarray:
    R = T[0:3, 0:3]
    t = T[0:3, 3]
    return points @ R.T + t
    
def make_T(R, t) -> np.ndarray: 
    if np.shape(R) != (3, 3):
        raise ValueError("[make_T]: R is invalid shape")

    r_t_r = np.linalg.matmul(R.T, R)
    
    if not np.allclose(r_t_r, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1.0) > 1e-6:
        raise ValueError("[make_T]: R is an invalid matrix due to identity malform or det invalidation")
    if len(t) != 3:
        raise ValueError("[make_T]: t is invalid length")
    
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = t
    return T

def invert_T(T) -> np.ndarray:
    return np.linalg.inv(T)

def rot_x(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    
def rot_y(a) -> np.array:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_z(a) -> np.array:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])