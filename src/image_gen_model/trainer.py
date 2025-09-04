"""
Training and fine-tuning module for image generation models.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import StableDiffusionPipeline, DDPMScheduler
from diffusers.optimization import get_scheduler
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from PIL import Image
import json
from typing import Dict, List, Optional, Union, Any
from pathlib import Path
import logging

from .config import Config, TrainingConfig


class ImageDataset(Dataset):
    """Dataset class for image-caption pairs."""
    
    def __init__(self, data_path: str, tokenizer, size: int = 512, 
                 center_crop: bool = True, random_flip: bool = True):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to dataset directory or JSON file
            tokenizer: Text tokenizer
            size: Image size
            center_crop: Whether to center crop images
            random_flip: Whether to randomly flip images
        """
        self.tokenizer = tokenizer
        self.size = size
        self.center_crop = center_crop
        self.random_flip = random_flip
        
        # Load data
        if data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                self.data = json.load(f)
        else:
            # Load from directory structure
            self.data = self._load_from_directory(data_path)
    
    def _load_from_directory(self, data_path: str) -> List[Dict]:
        """Load data from directory structure."""
        data = []
        data_path = Path(data_path)
        
        # Look for JSON files or image files with captions
        for json_file in data_path.glob("*.json"):
            with open(json_file, 'r') as f:
                data.extend(json.load(f))
        
        # If no JSON files, look for images with corresponding text files
        if not data:
            for img_file in data_path.glob("*.jpg"):
                caption_file = img_file.with_suffix('.txt')
                if caption_file.exists():
                    with open(caption_file, 'r') as f:
                        caption = f.read().strip()
                    data.append({
                        "image": str(img_file),
                        "caption": caption
                    })
        
        return data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image = Image.open(item["image"]).convert("RGB")
        
        # Resize and crop
        if self.center_crop:
            image = self._center_crop(image)
        else:
            image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
        
        # Random flip
        if self.random_flip and torch.rand(1) > 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        
        # Convert to tensor and normalize
        image = torch.from_numpy(np.array(image)).float() / 255.0
        image = image.permute(2, 0, 1)  # HWC to CHW
        image = (image - 0.5) / 0.5  # Normalize to [-1, 1]
        
        # Tokenize caption
        caption = item["caption"]
        text_inputs = self.tokenizer(
            caption,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "pixel_values": image,
            "input_ids": text_inputs.input_ids.flatten(),
        }
    
    def _center_crop(self, image: Image.Image) -> Image.Image:
        """Center crop image to square."""
        width, height = image.size
        size = min(width, height)
        left = (width - size) // 2
        top = (height - size) // 2
        right = left + size
        bottom = top + size
        return image.crop((left, top, right, bottom))


class ModelTrainer:
    """Trainer class for fine-tuning diffusion models."""
    
    def __init__(self, config: Config):
        """
        Initialize trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.accelerator = Accelerator(
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            mixed_precision=config.training.mixed_precision,
        )
        
        # Set seed
        set_seed(42)
        
        # Setup logging
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=logging.INFO,
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize model and components
        self._setup_model()
        self._setup_optimizer()
        self._setup_scheduler()
    
    def _setup_model(self):
        """Setup the diffusion model."""
        # Load pretrained model
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.config.model.name,
            torch_dtype=self.config.model.torch_dtype,
        )
        
        # Enable memory efficient attention
        if self.config.model.enable_memory_efficient_attention:
            self.pipe.enable_attention_slicing()
        
        # Enable CPU offload if specified
        if self.config.model.enable_cpu_offload:
            self.pipe.enable_sequential_cpu_offload()
        
        # Get components
        self.unet = self.pipe.unet
        self.text_encoder = self.pipe.text_encoder
        self.tokenizer = self.pipe.tokenizer
        self.noise_scheduler = self.pipe.scheduler
        
        # Freeze text encoder
        self.text_encoder.requires_grad_(False)
        
        # Enable gradient checkpointing
        if self.config.training.gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
    
    def _setup_optimizer(self):
        """Setup optimizer."""
        # Only optimize UNet parameters
        params_to_optimize = self.unet.parameters()
        
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            lr=self.config.training.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            eps=1e-08,
        )
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        # This will be set up after we know the total number of training steps
        self.lr_scheduler = None
    
    def _setup_dataloader(self, dataset: ImageDataset) -> DataLoader:
        """Setup data loader."""
        return DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.dataloader_num_workers,
            pin_memory=True,
        )
    
    def train(self, dataset: ImageDataset, validation_dataset: Optional[ImageDataset] = None):
        """
        Train the model.
        
        Args:
            dataset: Training dataset
            validation_dataset: Optional validation dataset
        """
        # Setup data loader
        train_dataloader = self._setup_dataloader(dataset)
        
        # Calculate total training steps
        num_update_steps_per_epoch = len(train_dataloader) // self.config.training.gradient_accumulation_steps
        max_train_steps = self.config.training.num_epochs * num_update_steps_per_epoch
        
        # Setup scheduler
        self.lr_scheduler = get_scheduler(
            "constant",
            optimizer=self.optimizer,
            num_warmup_steps=self.config.training.warmup_steps,
            num_training_steps=max_train_steps,
        )
        
        # Prepare for training
        self.unet, self.optimizer, train_dataloader, self.lr_scheduler = self.accelerator.prepare(
            self.unet, self.optimizer, train_dataloader, self.lr_scheduler
        )
        
        # Training loop
        global_step = 0
        progress_bar = tqdm(
            range(max_train_steps),
            initial=global_step,
            desc="Steps",
            disable=not self.accelerator.is_local_main_process,
        )
        
        for epoch in range(self.config.training.num_epochs):
            self.unet.train()
            
            for step, batch in enumerate(train_dataloader):
                with self.accelerator.accumulate(self.unet):
                    # Convert images to latent space
                    latents = self.pipe.vae.encode(batch["pixel_values"]).latent_dist.sample()
                    latents = latents * self.pipe.vae.config.scaling_factor
                    
                    # Sample noise
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, self.noise_scheduler.config.num_train_timesteps,
                        (latents.shape[0],), device=latents.device
                    ).long()
                    
                    # Add noise to latents
                    noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
                    
                    # Get text embeddings
                    encoder_hidden_states = self.text_encoder(batch["input_ids"])[0]
                    
                    # Predict noise
                    model_pred = self.unet(
                        noisy_latents, timesteps, encoder_hidden_states
                    ).sample
                    
                    # Calculate loss
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                    
                    # Backward pass
                    self.accelerator.backward(loss)
                    
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            self.unet.parameters(), self.config.training.max_grad_norm
                        )
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                # Logging
                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    
                    if global_step % self.config.training.logging_steps == 0:
                        self.logger.info(f"Step {global_step}, Loss: {loss.item():.4f}")
                
                # Save checkpoint
                if (self.accelerator.sync_gradients and 
                    global_step % self.config.training.save_steps == 0):
                    self._save_checkpoint(global_step)
        
        # Save final model
        self._save_final_model()
    
    def _save_checkpoint(self, step: int):
        """Save training checkpoint."""
        save_path = os.path.join(self.config.training.output_dir, f"checkpoint-{step}")
        os.makedirs(save_path, exist_ok=True)
        
        # Save UNet
        unwrapped_unet = self.accelerator.unwrap_model(self.unet)
        unwrapped_unet.save_pretrained(os.path.join(save_path, "unet"))
        
        # Save optimizer state
        torch.save(self.optimizer.state_dict(), os.path.join(save_path, "optimizer.pt"))
        
        self.logger.info(f"Checkpoint saved at step {step}")
    
    def _save_final_model(self):
        """Save the final trained model."""
        save_path = os.path.join(self.config.training.output_dir, "final_model")
        os.makedirs(save_path, exist_ok=True)
        
        # Save UNet
        unwrapped_unet = self.accelerator.unwrap_model(self.unet)
        unwrapped_unet.save_pretrained(os.path.join(save_path, "unet"))
        
        # Save pipeline
        self.pipe.save_pretrained(save_path)
        
        self.logger.info(f"Final model saved to {save_path}")


# Import numpy for the dataset
import numpy as np
