# vision_craft/utils/visualization.py

import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from typing import List

def show_image_with_masks_and_boxes(image: np.ndarray, masks: List[np.ndarray], boxes: List[list], labels: List[str], title: str = "Segmentation Result"):
    """
    Displays an image with overlaid masks and bounding boxes.
    """
    plt.figure(figsize=(12, 12))
    plt.imshow(image)
    
    ax = plt.gca()
    ax.set_autoscale_on(False)
    
    colors = plt.cm.get_cmap("hsv", len(masks) + 1)
    
    for i, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
        color = colors(i)
        
        # Draw mask
        if mask.any():
            colored_mask = np.zeros_like(image, dtype=np.uint8)
            colored_mask[mask] = (np.array(color[:3]) * 255).astype(np.uint8)
            blended = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)
            plt.imshow(blended) # Re-draw blended image to keep it on top
            
            # Find contours to draw a boundary
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (int(c*255) for c in color[:3]), 2)


    # Re-draw the original image boundaries after blending
    plt.imshow(image)

    # Draw boxes and labels on top of everything
    for i, (box, label) in enumerate(zip(boxes, labels)):
        color = colors(i)
        x0, y0, x1, y1 = box
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, edgecolor=color, facecolor=(0,0,0,0), lw=2))
        ax.text(x0, y0 - 5, label, color='white', backgroundcolor=color, fontsize=12)

    plt.title(title)
    plt.axis('off')
    plt.show()


def visualize_dino_features(feature_map: torch.Tensor) -> np.ndarray:
    """
    Visualizes high-dimensional DINOv3 features using PCA.
    Args:
        feature_map (torch.Tensor): A tensor of shape (H, W, C) where C is the feature dim.
    Returns:
        np.ndarray: An RGB image representing the features.
    """
    h, w, c = feature_map.shape
    features = feature_map.reshape(-1, c).cpu().numpy()

    pca = PCA(n_components=3)
    pca_features = pca.fit_transform(features)

    # Normalize features to 0-1 range for visualization
    pca_features = (pca_features - pca_features.min(axis=0)) / (pca_features.max(axis=0) - pca_features.min(axis=0))
    
    # Reshape back to image format
    feature_viz_image = pca_features.reshape(h, w, 3)
    
    return (feature_viz_image * 255).astype(np.uint8)


def create_video_visualization(original_frames: List[np.ndarray], processed_frames: List[np.ndarray]) -> List[np.ndarray]:
    """
    Creates a side-by-side comparison video.
    """
    output_frames = []
    for orig_frame, proc_frame in zip(original_frames, processed_frames):
        # Ensure both frames have the same height
        h = min(orig_frame.shape[0], proc_frame.shape[0])
        orig_frame = orig_frame[:h, :, :]
        proc_frame = proc_frame[:h, :, :]
        
        combined_frame = np.concatenate((orig_frame, proc_frame), axis=1)
        output_frames.append(combined_frame)
    return output_frames