"""
Example script for training/fine-tuning a model.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from image_gen_model import ModelTrainer, ImageDataset, Config

def main():
    """Example of training a model with custom dataset."""
    
    # Load configuration
    config = Config()
    
    # Modify config for example training
    config.training.num_epochs = 5  # Short training for example
    config.training.batch_size = 1
    config.training.save_steps = 100
    config.training.output_dir = "./example_outputs"
    
    # Create example dataset (you would replace this with your actual dataset)
    print("📁 Setting up dataset...")
    # Note: You need to create a dataset directory with images and captions
    # For this example, we'll assume you have data in ./data/datasets/
    
    try:
        # Initialize trainer
        trainer = ModelTrainer(config)
        
        # Create dataset (this will fail if no data exists)
        dataset = ImageDataset(
            data_path=config.data.dataset_path,
            tokenizer=trainer.tokenizer,
            size=config.data.image_size,
            center_crop=config.data.center_crop,
            random_flip=config.data.random_flip
        )
        
        print(f"📊 Dataset loaded with {len(dataset)} samples")
        
        # Start training
        print("🚀 Starting training...")
        trainer.train(dataset)
        
        print("✅ Training completed!")
        
    except FileNotFoundError:
        print("❌ Dataset not found. Please create a dataset in ./data/datasets/")
        print("   Expected structure:")
        print("   data/datasets/")
        print("   ├── images/")
        print("   │   ├── image1.jpg")
        print("   │   ├── image1.txt")
        print("   │   └── ...")
        print("   └── metadata.json (optional)")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")

if __name__ == "__main__":
    main()
