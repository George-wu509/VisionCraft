# VisionCraft: Open-Vocabulary Object Tracking and Segmentation in Dynamic Video Scenes using DINOv3

In the current AI landscape, numerous powerful models exist for specific visual tasks, but integrating them into a cohesive and robust system is a significant challenge. VisionCraft solves this problem by providing a single, high-level API that orchestrates cutting-edge models for zero-shot, open-vocabulary perception and editing. Whether you want to segment an object from a text prompt, track it through a dynamic video scene, or replace it entirely using generative AI, VisionCraft provides the tools to do so with just a few lines of code.

## Key Features

**Text-Prompted Segmentation**: Identify and segment any object in images or videos using natural language prompts (e.g., "the person in the blue shirt").

**Robust Video Object Tracking**: Track multiple objects through complex scenes, even with occlusions, while maintaining consistent IDs across frames.

**High-Resolution Feature Visualization**: Generate and visualize dense semantic features from the DINOv3 backbone for a deeper, pixel-level understanding of your visuals.

**Temporally Consistent Automatic Mask Generation**: Segment all objects in a video while ensuring masks are smooth and flicker-free across frames.

**Generative Video Inpainting**: Replace objects in videos based on text prompts (e.g., "replace the bench with a sofa") with temporally consistent and high-quality results.

## Core Technology Stack

VisionCraft is built on a "best-of-breed" philosophy, integrating the best models for each specific task:

| Task                      | Model                                  | Reason                                                               |
| ------------------------- | -------------------------------------- | -------------------------------------------------------------------- |
| Semantic Feature Extraction | **DINOv3** | State-of-the-art, high-resolution dense features.                    |
| Text-to-Object Detection  | **Grounding DINO** | Open-vocabulary detector that links text to image regions.           |
| Promptable Segmentation   | **Segment Anything 2 (SAM 2)** | Extremely powerful segmentation model with native video capabilities.  |
| Video Object Tracking     | **Cutie** | A leading Video Object Segmentation (VOS) model for robust tracking. |
| Generative Inpainting     | **Temporally-Aware Video Diffusion** | Specialized video diffusion models for flicker-free generative edits.  |

## Project Structure

The repository is organized to separate the core library logic from examples and tests, promoting modularity and ease of use.

```bash
vision-craft/
│
├── vision_craft/
│   ├── __init__.py               # Makes the library importable and defines version
│   ├── vision_craft.py           # Main API Class: VisionCraft
│   │
│   ├── core/
│   │   ├── models.py             # Handles loading and management of all AI models
│   │   └── pipelines.py          # Implements the core logic for image and video tasks
│   │
│   └── utils/
│       ├── data_utils.py         # Helper functions for loading/saving images and videos
│       └── visualization.py      # Functions for plotting masks, boxes, and features
│
├── examples/
│   ├── image_processing_demo.ipynb  # Jupyter notebook for image-based tasks
│   └── video_processing_demo.ipynb  # Jupyter notebook for video-based tasks
│
├── pyproject.toml                # Modern Python package configuration and dependencies
├── setup.py                      # Compatibility shim for packaging
├── environment.yml               # Conda environment file for developers
└── README.md                     # This file

```


## Installation

You can install VisionCraft for regular use or for development purposes. A GPU with CUDA is highly recommended for performance.

### 1. Standard Installation (For Users)

Clone the repository and install the package directly using pip. This will handle all required dependencies automatically based on pyproject.toml.

```bash
git clone https://github.com/your-username/vision-craft.git
cd vision-craft
pip install .
```

### 2. Developer Installation
If you wish to modify the code or contribute, set up a development environment and install the library in "editable" mode.
```bash
git clone https://github.com/your-username/vision-craft.git
cd vision-craft

# Create and activate a Conda environment
conda env create -f environment.yml
conda activate vision-craft

# Install the package in editable mode
pip install -e .
```

## Quick Start

The main entry point is the VisionCraft class. Here is a simple example demonstrating its core capabilities.

```python
from vision_craft import VisionCraft
from vision_craft.utils import load_image, save_video, get_video_properties
from vision_craft.utils.visualization import show_image_with_masks_and_boxes
import os

# --- Setup ---
# Create directories for sample data and results
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)
# Download sample files (you can replace these with your own)
# !wget -q -O data/sample_image.jpg "URL_TO_IMAGE"
# !wget -q -O data/sample_video.mp4 "URL_TO_VIDEO"

# Initialize the master class. This will load all necessary models.
# Make sure to provide the path to your downloaded SAM 2 checkpoint.
vc = VisionCraft(device='cuda', sam2_checkpoint_path='path/to/your/sam2_checkpoint.pt')


# --- Image Processing Example ---
print("--- Running Image Processing Demo ---")
image = load_image('data/sample_image.jpg')
prompt = "the person in the white shirt"

# 1. Segment an object in the image from a text prompt
masks, boxes, labels, _ = vc.segment_image_from_text(image, text_prompt=prompt)

# 2. Visualize the results
print(f"Found {len(masks)} object(s) matching the prompt.")
if masks:
    show_image_with_masks_and_boxes(
        image,
        masks,
        boxes,
        labels,
        title=f"Result for: '{prompt}'"
    )

# --- Video Processing Example ---
print("\n--- Running Video Processing Demo ---")
video_path = 'data/sample_video.mp4'
output_path = 'results/inpainted_video.mp4'
object_prompt = "the car"
replace_prompt = "a futuristic spaceship"

# 1. Inpaint (replace) an object in a video using text prompts
inpainted_frames = vc.inpaint_video(
    video_path=video_path,
    object_to_replace_prompt=object_prompt,
    replace_with_prompt=replace_prompt
)

# 2. Save the resulting video
if inpainted_frames:
    _, _, fps = get_video_properties(video_path)
    save_video(inpainted_frames, output_path, fps if fps > 0 else 30)
    print(f"Video processing complete. Result saved to: {output_path}")
```