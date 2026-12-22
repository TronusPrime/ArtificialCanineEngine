import numpy as np

def cost_curve(left, right, u, v, half, max_disp) -> np.ndarray:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)

    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("[cost_curve]: pictures must be 2-D")
    if left.shape != right.shape:
        raise ValueError("[cost_curve]: pictures differ in shape")
    if half < 1 or max_disp < 0:
        raise ValueError("[cost_curve]: half must be >= 1 and max_disp >= 0")

    h, w = left.shape
    if u - half < 0 or u + half > w - 1 or v - half < 0 or v + half > h - 1:
        raise ValueError("[cost_curve]: patch does not fit inside the picture")

    n = min(max_disp, u - half) + 1
    patch = left[v - half : v + half + 1, u - half : u + half + 1]

    costs = np.zeros(n)
    for d in range(n):
        window = right[v - half : v + half + 1, u - d - half : u - d + half + 1]
        costs[d] = np.sum(np.abs(window - patch))
    return costs

def subpixel_minimum(costs) -> float:
    costs = np.asarray(costs, dtype=float)
    if len(costs) == 0:
        raise ValueError("[subpixel_minimum]: empty cost curve")
    i = int(np.argmin(costs))
    if i == 0 or i == len(costs) - 1:
        return float(i)
    
    c_minus = costs[i - 1]
    c0 = costs[i]
    c_plus = costs[i + 1]

    denom = 2 * (c_minus - 2 * c0 + c_plus)
    if denom <= 0:
        return float(i)

    offset = (c_minus - c_plus) / (2 * (c_minus - 2 * c0 + c_plus))
    return float(i + offset)

def patch_disparity(left, right, u, v, half=7, max_disp=128, max_ratio=0.8):
    c = cost_curve(left, right, u, v, half, max_disp)
    i = int(np.argmin(c))

    if i == 0 or i == len(c) - 1:
        return None

    elsewhere = np.delete(c, [i - 1, i, i + 1])
    if len(elsewhere) == 0:
        return None
    
    if c[i] >= max_ratio * elsewhere.min():
        return None

    return subpixel_minimum(c)

def box_disparity(left, right, box, half=7, max_disp=128, max_ratio=0.8, min_patches=3) -> tuple[float, float] | None:
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("[box_disparity]: box has no area")

    h, w = np.shape(left)[:2]
    found = []
    for fy in (0.3, 0.5, 0.7):
        for fx in (0.3, 0.5, 0.7):
            u = int(round(x1 + fx * (x2 - x1)))
            v = int(round(y1 + fy * (y2 - y1)))
            if u - half < 0 or u + half > w - 1 or v - half < 0 or v + half > h - 1:
                continue
            d = patch_disparity(left, right, u, v, half, max_disp, max_ratio)
            if d is not None:
                found.append(d)

    if len(found) < min_patches:
        return None

    found = np.array(found)
    med = np.median(found)
    mad = np.median(np.abs(found - med))
    sigma = max(1.4826 * mad, 0.25)
    return float(med), float(sigma)
