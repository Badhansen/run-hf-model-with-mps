# Orpheus 3B with MPS

This project provides a Python implementation for running the Orpheus 3B language model with Apple Metal Performance Shaders (MPS) acceleration on macOS. It includes utilities for downloading models and running inference with optimized performance.

## Features

-   **MPS Acceleration**: Utilizes Apple Silicon GPU acceleration for faster inference
-   **Model Downloader**: Securely downloads Hugging Face models with retry logic
-   **MPS Diagnostics**: Built-in checks for MPS availability and compatibility
-   **Memory Optimization**: Uses float16 precision for efficient memory usage
-   **Automatic Fallback**: Falls back to CPU if MPS is unavailable

## Prerequisites

-   **macOS 12.3+** with Apple Silicon (M1/M2/M3) for MPS support
-   **Python 3.8+**
-   **Hugging Face account and API token**: Get yours at https://huggingface.co/settings/tokens

## Installation

1. **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd Orpheus3BwithMPS
    ```

2. **Create and activate a virtual environment:**

    ```bash
    python3 -m venv myenv
    source myenv/bin/activate  # On Windows: myenv\Scripts\activate
    ```

3. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Configuration

1. **Set up your Hugging Face token:**
    - Create a `.env` file in the project root
    - Add your Hugging Face token:
        ```
        HF_TOKEN=your_hugging_face_token_here
        ```

## Usage

### Running the Model

1. **Activate the virtual environment:**

    ```bash
    source myenv/bin/activate
    ```

2. **Run the main inference script:**
    ```bash
    python main.py
    ```

This will:

-   Check MPS availability and compatibility
-   Load the Orpheus 3B model from `models/eng_july_2_model/`
-   Generate a response to the default prompt
-   Display MPS diagnostics

### Downloading New Models

To download additional models from Hugging Face:

```bash
source myenv/bin/activate
python llm_downloader.py <repo_id> --save_path models/
```

**Example:**

```bash
python llm_downloader.py meta-llama/Llama-3.2-1B --save_path models/
```

### Help

For downloader options:

```bash
python llm_downloader.py --help
```

## Project Structure

```
├── main.py                    # Main inference script
├── llm_downloader.py          # Model download utility
├── models/                    # Downloaded models directory
│   └── eng_july_2_model/      # Orpheus 3B model files
├── myenv/                     # Virtual environment
├── .env                       # Environment variables (HF_TOKEN)
└── README.md                  # This file
```

## MPS Compatibility

The project automatically detects and uses MPS acceleration when available. If you encounter issues:

1. **Check PyTorch MPS support:**

    ```python
    import torch
    print(torch.backends.mps.is_available())
    ```

2. **Verify macOS version:** Requires macOS 12.3 or later

3. **Update PyTorch:** Ensure you have PyTorch 1.12+ with MPS support

## Troubleshooting

-   **"Could not find the `uv` binary"**: This project uses standard pip/virtualenv, not uv
-   **MPS errors**: The script will automatically fall back to CPU if MPS fails
-   **Memory issues**: The model uses float16 precision to reduce memory usage
-   **Token errors**: Ensure your HF_TOKEN is correctly set in the `.env` file

## Performance Notes

-   **MPS vs CPU**: MPS acceleration can provide 2-5x speedup on Apple Silicon
-   **Memory Usage**: The 3B model requires ~6GB RAM with float16 precision
-   **Generation Speed**: Expect 10-50 tokens/second depending on hardware
