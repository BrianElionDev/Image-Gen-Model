"""
Example script for image generation.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from image_gen_model import ImageGenerator, Config

def main():
    """Example of generating images with different configurations."""
    
    # Initialize generator with default settings
    generator = ImageGenerator()
    
    # Example prompts
    prompts = [
        "a beautiful sunset over mountains",
        "a futuristic city with flying cars",
        "a cute cat sitting on a windowsill",
        "abstract art with vibrant colors"
    ]
    
    print("🎨 Generating example images...")
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\nGenerating image {i}: {prompt}")
        
        # Generate and save image
        output_path = f"example_image_{i}.png"
        generator.generate_and_save(
            prompt=prompt,
            output_path=output_path,
            num_inference_steps=30,  # Faster generation for examples
            guidance_scale=7.5
        )
    
    print("\n✅ All example images generated!")

if __name__ == "__main__":
    main()
