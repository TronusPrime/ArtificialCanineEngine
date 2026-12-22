from ace_vision.frames import transform_points
import numpy as np

def distort(xy, dist) -> np.ndarray:
    if len(dist) != 5:
        raise ValueError("[distort]: dist has invalid len")
    
    xy = np.asarray(xy, dtype=float)
    x =  xy[:, 0]
    y =  xy[:, 1]
    k1, k2, p1, p2, k3 = dist[0], dist[1], dist[2], dist[3], dist[4]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], axis=1)

def project(points_cam, K, dist) -> np.ndarray:
    points_cam = np.asarray(points_cam, dtype=float)
    K = np.asarray(K, dtype=float)
    
    if len(dist) != 5:
        raise ValueError("[project]: dist has invalid len")
    X = points_cam[:, 0]
    Y = points_cam[:, 1]
    Z = points_cam[:, 2]

    if np.any(Z <= 0):
        raise ValueError("[project]: Z > 0")
    
    x = X/Z
    y = Y/Z
    xy = np.stack([x, y], axis=1)
    
    distorted = distort(xy, dist)
    
    xd =  distorted[:, 0]
    yd =  distorted[:, 1]
    
    fx, cx = K[0, 0], K[0, 2]
    fy, cy = K[1, 1], K[1, 2]
    
    u = fx * xd + cx
    v= fy * yd + cy
    return np.stack([u, v], axis=1)

def undistort(pixels, K, dist, iters=20) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=float)
    K = np.asarray(K, dtype=float)

    if len(dist) != 5:
        raise ValueError("[undistort]: dist has invalid len")
    
    u =  pixels[:, 0]
    v =  pixels[:, 1]
    
    fx, cx = K[0, 0], K[0, 2]
    fy, cy = K[1, 1], K[1, 2]

    xd = (u - cx) / fx
    yd = (v - cy) / fy
    
    target = np.stack([xd, yd], axis=1)
    guess = target.copy()
    
    for _ in range(iters):
        miss = target - distort(guess, dist)
        guess+=miss
    return guess    

def pixel_to_ray(u, v, K, dist) -> np.ndarray:
    if len(dist) != 5:
        raise ValueError("[pixel_to_ray]: dist has invalid len")
    
    pixels = [[u, v]]
    res = undistort(pixels, K, dist)
    x, y = res[0]
    arrow = np.array([x, y, 1.0])
    return arrow / np.linalg.norm(arrow)

def reprojection_rms(object_points, image_points, K, dist, R, t) -> float:
    if len(dist) != 5:
        raise ValueError("[reprojection_rms]: dist has invalid len")
    if len(object_points) == 0:
        raise ValueError("[reprojection_rms]: no points given")
    if len(object_points) != len(image_points):
        raise ValueError("[reprojection_rms]: object_points and image_points differ in length")

    object_points = np.asarray(object_points, dtype=float)
    image_points = np.asarray(image_points, dtype=float)
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)

    p_cam = object_points @ R.T + t
    p_projected = project(p_cam, K, dist)
    diff = p_projected - image_points
    per_corner = np.sum(diff**2, axis=1)
    return float(np.sqrt(np.mean(per_corner)))