import numpy as np

def binomial_blur(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError("[binomial_blur]: img dim is not 2")
    
    arr = img.astype(np.float64)
    
    padded_x = np.pad(arr, pad_width=((0,0), (1,1)), mode="reflect")
    blur_x = 0.25 * (padded_x[:, :-2] + 2 * padded_x[:, 1:-1] + padded_x[:, 2:])
    
    padded_y = np.pad(blur_x, pad_width=((1,1), (0,0)), mode="reflect")
    blur_y = 0.25 * (padded_y[:-2, :] + 2 * padded_y[1:-1, :] + padded_y[2:, :])
    
    return blur_y

def downsample2(img: np.ndarray) -> np.ndarray:
    return binomial_blur(img)[::2, ::2]
    
