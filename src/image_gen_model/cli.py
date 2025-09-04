"""
Command-line interface for the image generation model package.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .generator import ImageGenerator
from .cpu_generator import CPUImageGenerator
from .trainer import ModelTrainer, ImageDataset
from .config import Config, load_config


def generate_command(args):
    """Handle image generation command."""
    config = load_config(args.config)
    
    # Use CPU generator for CPU device, regular generator for others
    if config.model.device == "cpu":
        generator = CPUImageGenerator(
            model_name=config.model.name,
            torch_dtype=config.model.torch_dtype
        )
    else:
        generator = ImageGenerator(
            model_name=config.model.name,
            device=config.model.device,
            torch_dtype=config.model.torch_dtype
        )
    
    if args.interactive:
        generator.interactive_generate()
    else:
        if not args.prompt:
            print("Error: --prompt is required for non-interactive mode")
            sys.exit(1)
        
        generator.generate_and_save(
            prompt=args.prompt,
            output_path=args.output,
            num_images=args.num_images,
            num_inference_steps=config.generation.num_inference_steps,
            guidance_scale=config.generation.guidance_scale,
            width=config.generation.width,
            height=config.generation.height,
            seed=config.generation.seed
        )


def train_command(args):
    """Handle training command."""
    config = load_config(args.config)
    
    # Create datasets
    train_dataset = ImageDataset(
        data_path=config.data.dataset_path,
        tokenizer=None,  # Will be set by trainer
        size=config.data.image_size,
        center_crop=config.data.center_crop,
        random_flip=config.data.random_flip
    )
    
    # Initialize trainer
    trainer = ModelTrainer(config)
    
    # Start training
    trainer.train(train_dataset)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Image Generation Model CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate image interactively
  image-gen generate --interactive
  
  # Generate image from prompt
  image-gen generate --prompt "a beautiful sunset" --output sunset.png
  
  # Train model
  image-gen train --config configs/training.yaml
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate images")
    gen_parser.add_argument("--prompt", type=str, help="Text prompt for image generation")
    gen_parser.add_argument("--output", type=str, default="generated_image.png", 
                           help="Output file path")
    gen_parser.add_argument("--num-images", type=int, default=1, 
                           help="Number of images to generate")
    gen_parser.add_argument("--interactive", action="store_true", 
                           help="Run in interactive mode")
    gen_parser.add_argument("--config", type=str, help="Path to config file")
    gen_parser.set_defaults(func=generate_command)
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train/fine-tune model")
    train_parser.add_argument("--config", type=str, required=True, 
                             help="Path to training config file")
    train_parser.set_defaults(func=train_command)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
