import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def check_mps_support():
    # Built into PyTorch at compile time?
    mps_built = torch.backends.mps.is_built()
    # Runtime available on this machine?
    mps_available = torch.backends.mps.is_available()

    print(f"MPS support compiled in PyTorch: {mps_built}")
    print(f"MPS runtime available on this Mac: {mps_available}")

    if mps_built and mps_available:
        # quick sanity test: a tiny tensor operation on MPS
        try:
            x = torch.rand(3, 3, device="mps")
            y = x * 2
            print("✅ Successfully ran a tensor op on MPS!")
        except Exception as e:
            print("❌ Failed to run a tensor op on MPS:", e)
    else:
        print("⚠️  MPS not ready. Make sure you have macOS 12.3+ and torch 1.12+")

# Check MPS availability
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Load the model and tokenizer
model_name = "models/eng_july_2_model"  # or the specific Orpheus model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # Use float16 for memory efficiency
    device_map=device if device == "mps" else "auto"
)

# Generate text
def generate_text(prompt, max_length=512):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    check_mps_support()
    # Example usage
    prompt = "Explain quantum computing in simple terms:"
    response = generate_text(prompt)
    print(response)