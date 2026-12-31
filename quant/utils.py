import transformers
import torch
from datasets import load_dataset

def load_model(model_name, device):
    """
    Load a pretrained model from Hugging Face on eval mode and fp16
    """
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map=device, dtype=torch.float16)
    model.eval()
    return model

def get_layers(model):
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            layers.append({
                "name": name,
                "in_features": module.in_features,
                "out_features": module.out_features,
                "bias": module.bias is not None,
            })
    return layers

def distinct_layer_shapes(model):
    seen = {}
    for layer in get_layers(model):
        if "lm_head" in layer["name"]:
            continue
        shape = (layer["out_features"], layer["in_features"])
        seen.setdefault(shape, layer["name"])
    return seen

def get_encodings(model_name):
    """Get the encodings of the test set for a given model."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return tokenizer("\n\n".join(test["text"]), return_tensors="pt")