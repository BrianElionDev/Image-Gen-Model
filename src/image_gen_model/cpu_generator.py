"""
CPU-only image generation module using Stable Diffusion.
"""

import os
import torch
from typing import Optional, Union, List
from PIL import Image

# Force CPU usage by disabling CUDA before importing diffusers
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Additional environment variables to force CPU
os.environ["TORCH_USE_CUDA_DSA"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

# Set torch to CPU mode
torch.cuda.is_available = lambda: False

from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline


class CPUImageGenerator:
    """CPU-only image generator for systems without CUDA."""
    
    def __init__(self, model_name: str = "runwayml/stable-diffusion-v1-5", 
                 torch_dtype: torch.dtype = torch.float32):
        """
        Initialize the CPU image generator.
        
        Args:
            model_name: Hugging Face model name or path
            torch_dtype: PyTorch data type for the model
        """
        self.model_name = model_name
        self.torch_dtype = torch_dtype
        self.device = "cpu"
        
        self.pipe = None
        self._load_model()
    
    def _load_model(self):
        """Load the diffusion model pipeline on CPU."""
        try:
            print("🔧 Loading model on CPU...")
            
            # Load model without device_map (will load on CPU by default)
            if "xl" in self.model_name.lower():
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    self.model_name, 
                    torch_dtype=self.torch_dtype,
                    use_safetensors=True,
                    low_cpu_mem_usage=True
                )
            else:
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    self.model_name, 
                    torch_dtype=self.torch_dtype,
                    use_safetensors=True,
                    low_cpu_mem_usage=True
                )
            
            # Enable CPU optimizations
            self.pipe.enable_attention_slicing()
            self.pipe.enable_sequential_cpu_offload()
            
            print(f"✅ Model loaded on CPU")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("💡 Try installing CPU-only PyTorch: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu")
            raise
    
    def generate(self, prompt: str, num_images: int = 1, 
                num_inference_steps: int = 20, guidance_scale: float = 7.5,
                width: int = 512, height: int = 512,
                seed: Optional[int] = None) -> Union[Image.Image, List[Image.Image]]:
        """
        Generate image(s) from text prompt on CPU.
        
        Args:
            prompt: Text description of the image to generate
            num_images: Number of images to generate
            num_inference_steps: Number of denoising steps (default 20 for CPU speed)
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
        
        # Generate images (no autocast for CPU)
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
        print("🖼️  CPU Image Generator - Interactive Mode")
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
    generator = CPUImageGenerator()
    generator.interactive_generate()


if __name__ == "__main__":
    main()
