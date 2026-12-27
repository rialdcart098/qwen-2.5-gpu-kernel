import torch
import csv
from tqdm import tqdm
from quant.utils import load_model, get_encodings

def model_perplexity(model, encodings, device, max_length=2048, stride=2048):
    """
    Compute perplexity of a model on wikitext-2
    """
    seq_len = encodings.input_ids.size(1)
    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0
    for begin_loc in tqdm(range(0, seq_len, stride)):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            nll = outputs.loss
        num_valid_tokens = (target_ids != -100).sum().item()
        batch_size = target_ids.size(0)
        num_loss_tokens = num_valid_tokens - batch_size
        nll_sum += nll * num_loss_tokens
        n_tokens += num_loss_tokens
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break
    avg_nll = nll_sum / n_tokens
    perplexity = torch.exp(avg_nll)
    return perplexity.item()

if __name__ == "__main__":
    model_name = "Qwen/Qwen2.5-0.5B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(model_name, device)
    encodings = get_encodings(model_name)
    ppl = model_perplexity(model, encodings, device)
    with open('benchmark_results/perplexity.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Model', 'dtype', 'Group Size', 'Perplexity'])
        writer.writerow([model_name, str(model.dtype), 'N/A', ppl])