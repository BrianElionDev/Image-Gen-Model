# Image Generation Model - Setup Guide

## 🛠️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Image-Gen-Model.git
cd Image-Gen-Model
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the script

```bash
python generate.py
```

Enter your text prompt (e.g. "a futuristic city at sunset") and the generated image will be saved as `result.png`.

## 📦 Dependencies

Key libraries used:

- **torch** – PyTorch backend
- **diffusers** – Hugging Face library for diffusion models

You can generate a full requirements.txt with:

```bash
pip freeze > requirements.txt
```

## ⚡ Notes

- Currently configured to run on CPU. For GPU acceleration, replace:
  ```python
  pipe = pipe.to("cpu")
  ```
  with:
  ```python
  pipe = pipe.to("cuda")
  ```

- Some models require you to accept Hugging Face model terms before downloading.

## 📸 Example

```
Enter your prompt: A cyberpunk cityscape with neon lights
```

**Output:**
```
✅ Image saved as result.png
```