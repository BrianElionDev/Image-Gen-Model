"""
Image generation module using Stable Diffusion and other diffusion models.
"""

import os
import torch
from typing import Optional, Union, List
from PIL import Image

# Import diffusers after setting environment if needed
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline


class ImageGenerator:
    """Main class for generating images from text prompts."""
    
    def __init__(self, model_name: str = "runwayml/stable-diffusion-v1-5", 
                 device: str = "auto", torch_dtype: torch.dtype = torch.float32):
        """
        Initialize the image generator.
        
        Args:
            model_name: Hugging Face model name or path
            device: Device to run on ("auto", "cpu", "cuda", "mps")
            torch_dtype: PyTorch data type for the model
        """
        self.model_name = model_name
        self.torch_dtype = torch_dtype
        
        # Set device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"🔧 Using device: {self.device}")
            
        self.pipe = None
        self._load_model()
    
    def _load_model(self):
        """Load the diffusion model pipeline."""
        try:
            # Temporarily disable CUDA if using CPU
            if self.device == "cpu":
                original_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", None)
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            
            if "xl" in self.model_name.lower():
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    self.model_name, 
                    torch_dtype=self.torch_dtype,
                    use_safetensors=True
                )
            else:
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    self.model_name, 
                    torch_dtype=self.torch_dtype,
                    use_safetensors=True
                )
            
            # Restore CUDA_VISIBLE_DEVICES if it was set
            if self.device == "cpu" and original_cuda_visible is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible
            
            # CPU optimizations
            if self.device == "cpu":
                # Move to CPU explicitly
                self.pipe = self.pipe.to("cpu")
                # Enable memory efficient attention for CPU
                self.pipe.enable_attention_slicing()
                # Use sequential CPU offload for memory efficiency
                self.pipe.enable_sequential_cpu_offload()
            else:
                self.pipe = self.pipe.to(self.device)
            
            print(f"✅ Model loaded on {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def generate(self, prompt: str, num_images: int = 1, 
                num_inference_steps: int = 50, guidance_scale: float = 7.5,
                width: int = 512, height: int = 512,
                seed: Optional[int] = None) -> Union[Image.Image, List[Image.Image]]:
        """
        Generate image(s) from text prompt.
        
        Args:
            prompt: Text description of the image to generate
            num_images: Number of images to generate
            num_inference_steps: Number of denoising steps
            guidance_scale: How closely to follow the prompt
            width: Image width
            height: Image height
            seed: Random seed for reproducibility
            
        Returns:
            PIL Image or list of PIL Images
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call _load_model() first.")
        
        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        # CPU optimizations
        if self.device == "cpu":
            # Disable autocast for CPU
            result = self.pipe(
                prompt=prompt,
                num_images_per_prompt=num_images,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height
            )
        else:
            # Use autocast for GPU
            with torch.autocast(self.device):
                result = self.pipe(
                    prompt=prompt,
                    num_images_per_prompt=num_images,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height
                )
        
        images = result.images
        
        if num_images == 1:
            return images[0]
        return images
    
    def generate_and_save(self, prompt: str, output_path: str = "generated_image.png",
                         **kwargs) -> Image.Image:
        """
        Generate image and save to file.
        
        Args:
            prompt: Text description of the image
            output_path: Path to save the image
            **kwargs: Additional arguments for generate()
            
        Returns:
            Generated PIL Image
        """
        image = self.generate(prompt, **kwargs)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        image.save(output_path)
        print(f"✅ Image saved as {output_path}")
        
        return image
    
    def interactive_generate(self):
        """Interactive mode for generating images from user input."""
        print("🖼️  Image Generator - Interactive Mode")
        print("Type 'quit' to exit")
        
        while True:
            try:
                prompt = input("\nEnter your prompt: ").strip()
                
                if prompt.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not prompt:
                    print("❌ Please enter a valid prompt")
                    continue
                
                output_path = input("Output filename (default: result.png): ").strip()
                if not output_path:
                    output_path = "result.png"
                
                print("🎨 Generating image...")
                self.generate_and_save(prompt, output_path)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")


def main():
    """Main function for command-line usage."""
    generator = ImageGenerator()
    generator.interactive_generate()


if __name__ == "__main__":
    main()
