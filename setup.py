"""
Setup script for the Image Generation Model package.
"""

from setuptools import setup, find_packages
import os

# Read README for long description
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="image-gen-model",
    version="0.1.0",
    author="Brian Elion",
    author_email="brian@example.com",
    description="A comprehensive package for creating and fine-tuning image generation models",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/brianelion/image-gen-model",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
            "pre-commit>=3.0.0",
        ],
        "training": [
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
            "deepspeed>=0.10.0",
        ],
        "performance": [
            "xformers>=0.0.20",
            "flash-attn>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "image-gen=image_gen_model.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "image_gen_model": ["configs/*.yaml"],
    },
)
