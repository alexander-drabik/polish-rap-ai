import configparser

import torch
from tokenizers import Tokenizer

from .model import Model


def main():
    device = torch.device("cuda")

    conf = configparser.ConfigParser()
    conf.read("data/config.ini")
    context_length = conf.getint("Model", "context_length")
    topk = conf.getint("Inference", "topk")
    repeat_punishment = conf.getfloat("Inference", "repeat_punishement")
    repeat_punishment_decay = conf.getfloat("Inference", "repeat_punishement_decay")

    tokenizer = Tokenizer.from_file("data/processed/tokenizer.json")
    model: Model = torch.load("data/checkpoints/checkpoint.pt", weights_only=False)
    model.eval()

    prompt = ""
    while True:
        prompt = input("Enter prompt (or \"exit\"):")
        if prompt == "exit":
            break
        prompt = prompt.replace('\\n', '\n')
        print(prompt, end = "")

        input_tokens = torch.tensor(tokenizer.encode(prompt).ids, device=device).unsqueeze(0)
        counts = torch.zeros(tokenizer.get_vocab_size(), device=device)

        decoded_token = ""
        while decoded_token != "<|eos|>":
            with torch.no_grad():
                logits: torch.Tensor = model(input_tokens)[0, -1]
            logits = logits - counts * repeat_punishment
            top_logits, top_positions = logits.topk(topk)
            new_logits = torch.where(logits < top_logits[-1], torch.tensor(float('-inf')), logits).to(device)
            scores = new_logits.softmax(dim=0)
            next_token: int = int(scores.multinomial(num_samples=1).item())
            decoded_token = tokenizer.decode([next_token], skip_special_tokens=False)
            counts *= repeat_punishment_decay
            if not decoded_token.startswith("<|") and decoded_token != '\n':
                counts[next_token] += 1
            print(decoded_token, end="", flush=True)

            next_token_tensor = torch.tensor([[next_token]], device=device)
            input_tokens = torch.cat([input_tokens, next_token_tensor], dim=1)
            input_tokens = input_tokens[:, -context_length:]
