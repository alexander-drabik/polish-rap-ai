import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader


class RapDataset(Dataset):
    def __init__(self, text: str, tokenizer: Tokenizer, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        encoded = tokenizer.encode(text).ids
        for i in range(0, len(encoded)-max_length, stride):
            self.input_ids.append(encoded[i : i+max_length])
            self.target_ids.append(encoded[i+1 : i+max_length+1])
    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, index: int):
        return (
            torch.tensor(self.input_ids[index], dtype=torch.long),
            torch.tensor(self.target_ids[index], dtype=torch.long)
        )

class Attention(torch.nn.Module):
    def __init__(self, embedding_dim: int, attention_dim: int, dropout: int):
        super().__init__()
        self.attention_dim = attention_dim

        self.w_query = torch.nn.Linear(embedding_dim, attention_dim)
        self.w_key = torch.nn.Linear(embedding_dim, attention_dim)
        self.w_value = torch.nn.Linear(embedding_dim, attention_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = (self.w_query(x) @ self.w_key(x).transpose(-2, -1)) / (self.attention_dim**0.5)
        mask = torch.triu(torch.ones(x.shape[-2], x.shape[-2], device=x.device, dtype=torch.bool), diagonal=1)
        masked = scores.masked_fill(mask.bool(), -torch.inf)
        weights = self.dropout(torch.softmax(masked, -1))
        context_vec = weights @ self.w_value(x) 
        return context_vec       

class Model(torch.nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, context_length: int):
        super().__init__()
        self.token_embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)

    def forward(self, input_tokens: torch.Tensor):
        seq_len = input_tokens.shape[-1]

        token_embeddings = self.token_embedding_layer(input_tokens)
        pos_embeddings = self.pos_embedding_layer(torch.arange(seq_len))

        input_embeddings = token_embeddings + pos_embeddings
        print(input_embeddings.shape)


def main() -> None:
    tokenizer = Tokenizer.from_file("data/processed/tokenizer.json")
    data_text = ""
    with open("data/processed/dataset.txt") as f:
        data_text = f.read()

    model = Model(tokenizer.get_vocab_size(), 256, 1024)

    dataset = RapDataset(data_text, tokenizer, 1024, 128)
    data_loader = DataLoader(
        dataset, 
        batch_size=5, 
        shuffle=True, 
        drop_last=True
    )

    for inputs, targets in data_loader:
        model(inputs)
        break
