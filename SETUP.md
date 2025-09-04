# 🚀 Complete Setup Guide

This guide will walk you through setting up the Image Generation Model from scratch.

## 📋 Prerequisites

- Python 3.8 or higher
- Git
- At least 8GB RAM (16GB recommended)
- 10GB free disk space for models

## 🔧 Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd image_gen_model
```

### 2. Create Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

**For CPU-only (recommended for most users):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**For GPU with CUDA (if you have an NVIDIA GPU):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 🎨 Usage Examples

### Interactive Mode (Recommended for Beginners)

**CPU (Fast, 20 steps):**

```bash
python -m image_gen_model.cli generate --interactive --config configs/cpu_fast.yaml
```

**GPU (High Quality, 50 steps):**

```bash
python -m image_gen_model.cli generate --interactive --config configs/gpu.yaml
```

### Single Image Generation

**Basic:**

```bash
python -m image_gen_model.cli generate --prompt "a beautiful sunset over mountains" --output sunset.png --config configs/cpu_fast.yaml
```

**High Quality:**

```bash
python -m image_gen_model.cli generate --prompt "a detailed portrait of a cat wearing a crown" --output cat_king.png --config configs/gpu.yaml
```

**Multiple Images:**

```bash
python -m image_gen_model.cli generate --prompt "a futuristic city at night" --output city.png --num-images 4 --config configs/cpu_fast.yaml
```

## ⚙️ Configuration Files

### CPU Fast Config (`configs/cpu_fast.yaml`)

- **Inference Steps**: 20 (faster)
- **Model**: CompVis/stable-diffusion-v1-4
- **Device**: CPU
- **Best for**: Quick generation, testing, low-end hardware

### GPU Config (`configs/gpu.yaml`)

- **Inference Steps**: 50 (higher quality)
- **Model**: runwayml/stable-diffusion-v1-5
- **Device**: CUDA
- **Best for**: High-quality images, production use

### Default Config (`configs/default.yaml`)

- **Inference Steps**: 50
- **Device**: Auto-detect
- **Best for**: General use

## 🛠️ Troubleshooting

### "Torch not compiled with CUDA enabled"

**Solution**: You have CPU-only PyTorch but trying to use GPU config

```bash
# Use CPU config instead
python -m image_gen_model.cli generate --interactive --config configs/cpu_fast.yaml
```

### "Out of memory" Error

**Solution**: Use CPU config or reduce image size

```bash
# Edit configs/cpu_fast.yaml and change:
width: 256  # instead of 512
height: 256  # instead of 512
```

### Model Download Takes Forever

**Solution**: The first run downloads ~4GB model files

- Be patient, it only happens once
- Ensure stable internet connection
- Models are cached in `~/.cache/huggingface/`

### Generation is Very Slow

**Solutions**:

1. Use CPU fast config: `--config configs/cpu_fast.yaml`
2. Reduce inference steps in config file
3. Use smaller image size (256x256 instead of 512x512)

## 📁 Project Structure

```
image_gen_model/
├── configs/                 # Configuration files
│   ├── cpu_fast.yaml       # CPU-optimized config
│   ├── gpu.yaml            # GPU-optimized config
│   └── default.yaml        # Default config
├── src/image_gen_model/    # Source code
│   ├── cli.py              # Command-line interface
│   ├── generator.py        # Main generator
│   ├── cpu_generator.py    # CPU-only generator
│   └── config.py           # Configuration management
├── requirements.txt        # Dependencies
├── README.md              # Main documentation
└── SETUP.md               # This file
```

## 🎯 Common Use Cases

### 1. Quick Image Generation

```bash
python -m image_gen_model.cli generate --prompt "a cute robot" --output robot.png --config configs/cpu_fast.yaml
```

### 2. High-Quality Art

```bash
python -m image_gen_model.cli generate --prompt "masterpiece, detailed oil painting of a dragon" --output dragon.png --config configs/gpu.yaml
```

### 3. Batch Generation

```bash
# Generate multiple variations
python -m image_gen_model.cli generate --prompt "abstract art" --output abstract.png --num-images 5 --config configs/cpu_fast.yaml
```

### 4. Custom Size

Edit the config file to change image dimensions:

```yaml
generation:
  width: 1024
  height: 768
```

## 🔧 Advanced Configuration

### Custom Model

Edit config file to use different models:

```yaml
model:
  name: "stabilityai/stable-diffusion-2-1" # Different model
```

### Custom Settings

```yaml
generation:
  num_inference_steps: 30 # More steps = better quality, slower
  guidance_scale: 8.0 # Higher = follows prompt more closely
  width: 768 # Custom size
  height: 768
```

## 📞 Getting Help

1. **Check this guide first** - most issues are covered here
2. **Try CPU config** - works on any system
3. **Check system requirements** - ensure you have enough RAM/disk space
4. **Update dependencies** - `pip install --upgrade -r requirements.txt`

## 🎉 You're Ready!

Once setup is complete, you can:

- Generate images from text descriptions
- Experiment with different prompts
- Customize generation settings
- Train your own models (advanced)

Happy generating! 🎨✨
