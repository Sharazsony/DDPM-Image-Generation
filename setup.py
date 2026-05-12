"""
Setup configuration for DDPM-Image-Generation
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="ddpm-image-generation",
    version="0.1.0",
    author="Sharaz Sony",
    author_email="sharazsony@gmail.com",
    description="DDPM (Denoising Diffusion Probabilistic Models) for high-resolution image generation and reconstruction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Sharazsony/DDPM-Image-Generation",
    project_urls={
        "Bug Tracker": "https://github.com/Sharazsony/DDPM-Image-Generation/issues",
        "Documentation": "https://github.com/Sharazsony/DDPM-Image-Generation/blob/main/README.md",
        "Source Code": "https://github.com/Sharazsony/DDPM-Image-Generation",
    },
    packages=find_packages(exclude=["tests", "notebooks", "checkpoints", "outputs", "datasets"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=23.0.0",
            "pylint>=2.17.0",
            "mypy>=1.0.0",
            "pytest>=7.4.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ddpm-train=train:main",
            "ddpm-infer=inference:main",
        ],
    },
    keywords=[
        "diffusion",
        "ddpm",
        "image-generation",
        "image-reconstruction",
        "generative-model",
        "deep-learning",
        "pytorch",
        "computer-vision",
    ],
    zip_safe=False,
)
