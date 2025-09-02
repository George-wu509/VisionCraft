# vision_craft/utils/data_utils.py

import cv2
import numpy as np
from PIL import Image
from typing import Generator, List

def load_image(image_path: str) -> np.ndarray:
    """Loads an image from a file path into a NumPy array (RGB)."""
    image = Image.open(image_path).convert("RGB")
    return np.array(image)

def load_video_frames(video_path: str) -> Generator[np.ndarray, None, None]:
    """
    Loads a video and yields its frames one by one as NumPy arrays (RGB).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    cap.release()

def get_video_properties(video_path: str) -> (int, int, float):
    """Gets the width, height, and FPS of a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return width, height, fps


def save_video(frames: List[np.ndarray], output_path: str, fps: float):
    """
    Saves a list of frames (RGB NumPy arrays) to a video file.
    """
    if not frames:
        print("Warning: No frames to save.")
        return
        
    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        # Convert RGB to BGR for OpenCV
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
    out.release()