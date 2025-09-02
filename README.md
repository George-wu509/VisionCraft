# vision-craft/README.md

# VisionCraft: The Unified Library for Visual Understanding and Generation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

VisionCraft is a powerful Python library that unifies state-of-the-art foundation models to provide a seamless experience for advanced image and video understanding, tracking, and generative editing.

## Features

- **Text-Prompted Segmentation**: Identify and segment any object in images or videos using natural language prompts (e.g., "the person in the blue shirt").
- **Robust Video Object Tracking**: Track multiple objects through complex scenes, even with occlusions, maintaining consistent IDs.
- **High-Resolution Feature Visualization**: Generate and visualize dense semantic features from DINOv3 for a deeper understanding of your visuals.
- **Temporally Consistent Automatic Mask Generation**: Segment all objects in a video while ensuring masks are smooth and consistent across frames.
- **Generative Video Inpainting**: Replace objects in videos based on text prompts (e.g., "replace the bench with a sofa") with temporally consistent results.

## Core Technology Stack

VisionCraft is built on a "best-of-breed" philosophy, integrating the best models for each specific task:

| Task                      | Model                                  | Reason                                                               |
| ------------------------- | -------------------------------------- | -------------------------------------------------------------------- |
| Semantic Feature Extraction | **DINOv3** | State-of-the-art, high-resolution dense features.                    |
| Text-to-Object Detection  | **Grounding DINO** | Open-vocabulary detector that links text to image regions.           |
| Promptable Segmentation   | **Segment Anything 2 (SAM 2)** | Extremely powerful segmentation model with native video capabilities.  |
| Video Object Tracking     | **Cutie** | A leading Video Object Segmentation (VOS) model for robust tracking. |
| Generative Inpainting     | **Temporally-Aware Video Diffusion** | Specialized video diffusion models for flicker-free generative edits.  |


## Installation

There are two main ways to install VisionCraft: for regular use or for development.

### 1. Standard Installation (for using the library)

Clone the repository and install using `pip`. This command reads the `pyproject.toml` file and handles all dependencies automatically.


## Quick Start

The main entry point is the `VisionCraft` class. Here's how to perform common tasks.

```python
from vision_craft import VisionCraft
from vision_craft.utils.data_utils import load_image, save_video
from vision_craft.utils.visualization import show_image_with_masks_and_boxes

# Initialize the master class. This will load all necessary models.
# Specify device='cuda' for GPU acceleration.
vc = VisionCraft(device='cuda')

# --- Image Processing ---
image_path = 'path/to/your/image.jpg'
image = load_image(image_path)
prompt = "the person in the blue shirt"

# 1. Segment object from text
masks, boxes, phrases, confidences = vc.segment_image_from_text(image, text_prompt=prompt)
show_image_with_masks_and_boxes(image, masks, boxes, phrases)

# 2. Visualize DINOv3 features
feature_map_viz = vc.visualize_dino_features(image)
# ... display feature_map_viz ...

# 3. Inpaint an object
inpainted_image = vc.inpaint_image(
    image,
    mask=masks[0], # Use the mask from the segmented person
    prompt="a robot in a blue shirt"
)
# ... display inpainted_image ...


# --- Video Processing ---
video_path = 'path/to/your/video.mp4'
output_path = 'path/to/output/video.mp4'
video_prompt = "the car"

# 1. Track an object from a text prompt
tracked_video_frames = vc.track_object_in_video(video_path, text_prompt=video_prompt)
save_video(tracked_video_frames, output_path, fps=30)

# 2. Inpaint (replace) an object in a video
inpainted_video_frames = vc.inpaint_video(
    video_path,
    object_to_replace_prompt="the car",
    replace_with_prompt="a futuristic spaceship"
)
save_video(inpainted_video_frames, "inpainted_video.mp4", fps=30)