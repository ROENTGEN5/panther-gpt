import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import PantherConfig, Panther

CHECKPOINT_PATH = "checkpoints/best.pt"
TOKENIZER_NAME = "TinyLlama/TinyLlama_v1.1"

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=150, temperature=0.3, top_k = 40, device="cpu"):
    model.eval()
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]

        logits, _= model(idx_cond)
        logits = logits[:, -1, :] / temperature

        v, _= torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("inf")


        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        if next_id.item() == tokenizer.eos_token_id:
            break
        idx = torch.cat((idx, next_id), dim=1)

    return tokenizer.decode(idx[0].tolist())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    config = PantherConfig(**ckpt["config"])
    model = Panther(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded Panther from {CHECKPOINT_PATH} on {device}!")


    while True:
        prompt = input("\nPrompt (or 'quit): ")
        if prompt.strip().lower() == "quit":
            break
        print("promt + \n--- Panther ---")
        print(generate(model, tokenizer, prompt + "\n", device=device))

if __name__ == "__main__":
    main()