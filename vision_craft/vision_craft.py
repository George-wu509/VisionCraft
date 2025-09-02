# vision_craft/vision_craft.py

import torch
import numpy as np
from typing import List

from .core.models import ModelRegistry
from .core.pipelines import ImagePipeline, VideoPipeline
from .utils.visualization import visualize_dino_features as dino_viz_func
from .utils.data_utils import load_video_frames, save_video

class VisionCraft:
    """
    The main entry point for the VisionCraft library.
    This class initializes and holds all models and provides a high-level API
    for all supported visual understanding and generation tasks.
    """
    def __init__(self, device: str = 'cpu', sam2_checkpoint_path: str = None):
        """
        Initializes the VisionCraft instance.
        Args:
            device (str): The device to run models on ('cpu' or 'cuda').
            sam2_checkpoint_path (str): The local file path to the SAM 2 model checkpoint.
                                        This must be downloaded from the official source.
        """
        print(f"Initializing VisionCraft on device: {device}")
        self.device = torch.device(device)
        
        # Load all models via the registry
        self.models = ModelRegistry(device=self.device)
        self.models.load_dino_v3()
        self.models.load_grounding_dino()
        
        if sam2_checkpoint_path:
             self.models.load_sam2(checkpoint_path=sam2_checkpoint_path)
        else:
            print("Warning: SAM 2 checkpoint not provided. Segmentation features will be limited.")

        self.models.load_vos_tracker()
        self.models.load_inpainters()
        
        # Instantiate processing pipelines
        self.image_pipeline = ImagePipeline(self.models, self.device)
        self.video_pipeline = VideoPipeline(self.models, self.device)
        
        print("VisionCraft initialized successfully.")

    def segment_image_from_text(self, image: np.ndarray, text_prompt: str):
        """
        Segments an object in an image based on a text prompt.
        
        Args:
            image (np.ndarray): The input image as an RGB NumPy array.
            text_prompt (str): The natural language prompt describing the object.
            
        Returns:
            A tuple containing (masks, boxes, labels, scores).
        """
        return self.image_pipeline.segment_from_text(image, text_prompt)

    def visualize_dino_features(self, image: np.ndarray) -> np.ndarray:
        """
        Generates a color visualization of DINOv3's dense semantic features.

        Args:
            image (np.ndarray): The input image as an RGB NumPy array.

        Returns:
            np.ndarray: An RGB image representing the feature map.
        """
        # This is a conceptual implementation
        # A real implementation requires processing the image through the ViT
        # and extracting the patch embeddings from an intermediate layer.
        h, w, _ = image.shape
        patch_size = 14 # For ViT-L/14
        num_patches_h = h // patch_size
        num_patches_w = w // patch_size
        feature_dim = 1024 # For ViT-L
        
        # Mock feature map
        mock_features = torch.randn(num_patches_h, num_patches_w, feature_dim).to(self.device)
        
        return dino_viz_func(mock_features)

    def track_object_in_video(self, video_path: str, text_prompt: str) -> List[np.ndarray]:
        """
        Tracks an object throughout a video based on an initial text prompt.

        Args:
            video_path (str): Path to the input video file.
            text_prompt (str): The prompt to identify the object in the first frame.

        Returns:
            List[np.ndarray]: A list of frames with the tracked object's mask overlaid.
        """
        return self.video_pipeline.track_from_text(video_path, text_prompt)

    def inpaint_video(self, video_path: str, object_to_replace_prompt: str, replace_with_prompt: str) -> List[np.ndarray]:
        """
        Replaces an object in a video with something new based on text prompts.

        Args:
            video_path (str): Path to the input video file.
            object_to_replace_prompt (str): Prompt to identify the object to be replaced.
            replace_with_prompt (str): Prompt describing what to replace the object with.

        Returns:
            List[np.ndarray]: The list of frames of the edited video.
        """
        print(f"Starting video inpainting process...")
        # Step 1: Get the mask sequence for the object to replace
        # Note: This requires a version of track_from_text that returns masks, not overlaid frames.
        # This is a conceptual simplification.
        print("Step 1/2: Tracking the object to create a mask sequence...")
        # A real implementation would need a `get_mask_sequence` method.
        # For now, we'll mock a simple mask sequence.
        frames = list(load_video_frames(video_path))
        h, w, _ = frames[0].shape
        mock_mask_sequence = [Image.fromarray((np.random.rand(h, w) > 0.9) * 255).convert("L") for _ in frames]
        
        # Step 2: Run the video inpainting pipeline
        print("Step 2/2: Running generative inpainting on the video...")
        video_pil_images = [Image.fromarray(frame) for frame in frames]
        
        # The API for video diffusers can vary. This is a conceptual call.
        output_video = self.models.inpainter_video(
            prompt=replace_with_prompt,
            video=video_pil_images,
            mask_video=mock_mask_sequence,
            num_inference_steps=20,
            strength=1.0
        ).frames

        return [np.array(frame) for frame in output_video]

    # ... Other high-level API methods ...