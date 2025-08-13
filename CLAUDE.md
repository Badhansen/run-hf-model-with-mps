# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python project for running the Orpheus 3B language model with Apple Metal Performance Shaders (MPS) acceleration on macOS. The project consists of two main components:

1. **Model Downloader** (`llm_downloader.py`) - Downloads Hugging Face models with authentication and retry logic
2. **Model Runner** (`main.py`) - Loads and runs the Orpheus model using MPS acceleration for inference

## Architecture

### Core Components

- **main.py**: Main inference script that loads the Orpheus 3B model from local storage and runs text generation with MPS acceleration
- **llm_downloader.py**: Utility for securely downloading models from Hugging Face Hub with authentication
- **models/eng_july_2_model/**: Contains the pre-downloaded Orpheus 3B model files (LlamaForCausalLM architecture)
- **.env**: Contains environment variables, particularly the HF_TOKEN for Hugging Face authentication

### Model Details

The project uses a Llama-based model with the following specifications:
- Architecture: LlamaForCausalLM  
- Hidden size: 3072
- 28 hidden layers
- 24 attention heads
- 8 key-value heads
- Max position embeddings: 131,072
- Vocabulary size: 156,939

### MPS Integration

The code is specifically designed for Apple Silicon Macs and leverages:
- PyTorch MPS backend for GPU acceleration
- Automatic device detection (falls back to CPU if MPS unavailable)
- Float16 precision for memory efficiency
- MPS compatibility checks and diagnostics

## Common Commands

### Running the Model
```bash
python main.py
```

### Downloading Models
```bash
python llm_downloader.py <repo_id>
# Example: python llm_downloader.py meta-llama/Llama-3.2-1B
```

### Environment Setup
The project requires:
- A `.env` file with `HF_TOKEN` for Hugging Face authentication
- PyTorch with MPS support
- transformers library
- python-dotenv for environment variable loading

### MPS Diagnostics
The `check_mps_support()` function in main.py provides diagnostics for:
- MPS compilation status in PyTorch
- MPS runtime availability 
- Basic tensor operations test on MPS

## Development Notes

- Model files are stored locally in `models/` directory after download
- The downloader supports resume functionality for interrupted downloads
- All model loading uses `device_map="auto"` for optimal memory management
- Generation uses sampling with temperature=0.7 by default
- Error handling includes retry logic for model downloads and MPS fallback capabilities