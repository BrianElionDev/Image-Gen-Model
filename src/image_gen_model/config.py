"""
Configuration management for image generation models.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for model settings."""
    name: str = "runwayml/stable-diffusion-v1-5"
    device: str = "auto"
    torch_dtype: str = "float32"
    enable_memory_efficient_attention: bool = True
    enable_cpu_offload: bool = False


@dataclass
class GenerationConfig:
    """Configuration for image generation."""
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    num_images_per_prompt: int = 1
    seed: Optional[int] = None


@dataclass
class TrainingConfig:
    """Configuration for model training/fine-tuning."""
    learning_rate: float = 1e-4
    batch_size: int = 1
    num_epochs: int = 100
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 500
    save_steps: int = 500
    logging_steps: int = 10
    output_dir: str = "./outputs"
    dataloader_num_workers: int = 4
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True


@dataclass
class DataConfig:
    """Configuration for dataset handling."""
    dataset_path: str = "./data/datasets"
    image_size: int = 512
    center_crop: bool = True
    random_flip: bool = True
    caption_column: str = "caption"
    image_column: str = "image"
    max_train_samples: Optional[int] = None
    validation_split: float = 0.1


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    # Paths
    project_root: str = "."
    config_path: str = "./configs"
    model_cache_dir: str = "./data/models"
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Convert string torch_dtype to actual torch dtype
        if isinstance(self.model.torch_dtype, str):
            import torch
            dtype_map = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            self.model.torch_dtype = dtype_map.get(self.model.torch_dtype, torch.float32)
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Convert nested dictionaries to config objects
        if 'model' in config_dict:
            config_dict['model'] = ModelConfig(**config_dict['model'])
        if 'generation' in config_dict:
            config_dict['generation'] = GenerationConfig(**config_dict['generation'])
        if 'training' in config_dict:
            config_dict['training'] = TrainingConfig(**config_dict['training'])
        if 'data' in config_dict:
            config_dict['data'] = DataConfig(**config_dict['data'])
        
        return cls(**config_dict)
    
    def to_yaml(self, config_path: str):
        """Save configuration to YAML file."""
        config_dict = {
            'model': self.model.__dict__,
            'generation': self.generation.__dict__,
            'training': self.training.__dict__,
            'data': self.data.__dict__,
            'project_root': self.project_root,
            'config_path': self.config_path,
            'model_cache_dir': self.model_cache_dir,
        }
        
        # Convert torch dtype back to string
        if hasattr(self.model.torch_dtype, '__name__'):
            config_dict['model']['torch_dtype'] = self.model.torch_dtype.__name__
        
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    
    def create_directories(self):
        """Create necessary directories."""
        directories = [
            self.training.output_dir,
            self.data.dataset_path,
            self.model_cache_dir,
            self.config_path,
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or return default."""
    if config_path and os.path.exists(config_path):
        return Config.from_yaml(config_path)
    return get_default_config()
