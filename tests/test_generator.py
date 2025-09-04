"""
Tests for the image generator module.
"""

import pytest
import torch
from unittest.mock import Mock, patch
from image_gen_model.generator import ImageGenerator


class TestImageGenerator:
    """Test cases for ImageGenerator class."""
    
    def test_init_default(self):
        """Test default initialization."""
        with patch('image_gen_model.generator.StableDiffusionPipeline') as mock_pipeline:
            generator = ImageGenerator()
            assert generator.model_name == "runwayml/stable-diffusion-v1-5"
            assert generator.torch_dtype == torch.float32
            mock_pipeline.from_pretrained.assert_called_once()
    
    def test_init_custom_model(self):
        """Test initialization with custom model."""
        with patch('image_gen_model.generator.StableDiffusionPipeline') as mock_pipeline:
            generator = ImageGenerator(
                model_name="custom/model",
                device="cpu",
                torch_dtype=torch.float16
            )
            assert generator.model_name == "custom/model"
            assert generator.device == "cpu"
            assert generator.torch_dtype == torch.float16
    
    def test_device_auto_detection(self):
        """Test automatic device detection."""
        with patch('image_gen_model.generator.StableDiffusionPipeline'):
            with patch('torch.cuda.is_available', return_value=True):
                generator = ImageGenerator(device="auto")
                assert generator.device == "cuda"
            
            with patch('torch.cuda.is_available', return_value=False):
                with patch('torch.backends.mps.is_available', return_value=True):
                    generator = ImageGenerator(device="auto")
                    assert generator.device == "mps"
            
            with patch('torch.cuda.is_available', return_value=False):
                with patch('torch.backends.mps.is_available', return_value=False):
                    generator = ImageGenerator(device="auto")
                    assert generator.device == "cpu"
    
    @patch('image_gen_model.generator.StableDiffusionPipeline')
    def test_generate_single_image(self, mock_pipeline):
        """Test generating a single image."""
        # Mock the pipeline
        mock_pipe = Mock()
        mock_pipeline.from_pretrained.return_value = mock_pipe
        
        # Mock the generation result
        mock_image = Mock()
        mock_pipe.return_value.images = [mock_image]
        
        generator = ImageGenerator()
        result = generator.generate("test prompt")
        
        assert result == mock_image
        mock_pipe.assert_called_once()
    
    @patch('image_gen_model.generator.StableDiffusionPipeline')
    def test_generate_multiple_images(self, mock_pipeline):
        """Test generating multiple images."""
        # Mock the pipeline
        mock_pipe = Mock()
        mock_pipeline.from_pretrained.return_value = mock_pipe
        
        # Mock the generation result
        mock_images = [Mock(), Mock()]
        mock_pipe.return_value.images = mock_images
        
        generator = ImageGenerator()
        result = generator.generate("test prompt", num_images=2)
        
        assert result == mock_images
        mock_pipe.assert_called_once()
    
    @patch('image_gen_model.generator.StableDiffusionPipeline')
    @patch('PIL.Image.Image.save')
    def test_generate_and_save(self, mock_save, mock_pipeline):
        """Test generating and saving an image."""
        # Mock the pipeline
        mock_pipe = Mock()
        mock_pipeline.from_pretrained.return_value = mock_pipe
        
        # Mock the generation result
        mock_image = Mock()
        mock_pipe.return_value.images = [mock_image]
        
        generator = ImageGenerator()
        result = generator.generate_and_save("test prompt", "test.png")
        
        assert result == mock_image
        mock_save.assert_called_once_with("test.png")
