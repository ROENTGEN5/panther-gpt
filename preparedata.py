import os
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

TOKENIZER_NAME = "TinyLlama/TinyLlama_v1.1"
DATASET_NAME = "Nan-Do/code-search-net-python"
OUT_DIR = "data"
VAL_RATIO = 0.05

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    eos_id = tokenizer.eos_token_id

    dataset  = load_dataset(DATASET_NAME, split="train")


    chunks = []
    for i, row in enumerate(dataset):
        code = row.get("code") or row.get("func_code_string") or ""
        summary = row.get("summary")or ""
        if not code.strip(): continue
        if summary.strip():
            text = f"# {summary.strip()}\n{code.strip()}"
        else:
            text = code.strip()

        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(eos_id)
        chunks.append(np.array(ids, dtype=np.uint16))

        if (i + 1) % 25000 == 0:
            print(f"Processed {i + 1} examples...")



    all_tokens = np.concatenate(chunks)

    split_idx = int(len(all_tokens) * (1 - VAL_RATIO))
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    train_tokens.tofile(os.path.join(OUT_DIR, "train.bin"))
    val_tokens.tofile(os.path.join(OUT_DIR, "val.bin"))
    print(f"Done! Train tokens: {len(train_tokens):,} | Val tokens: {len(val_tokens):,}")
    
if __name__ =="__main__":
    main()