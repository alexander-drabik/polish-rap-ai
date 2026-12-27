import configparser
import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset
from torch.utils.data.dataloader import DataLoader

from .model import Attention, FeedForward, Model, TransformerBlock


class RapDataset(Dataset):
    def __init__(self, text: str, tokenizer: Tokenizer, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        lines = text.splitlines()
        chunk_size = 2000
        chunks = [
            "\n".join(lines[i : i + chunk_size])
            + ("\n" if i + chunk_size < len(lines) else "")
            for i in range(0, len(lines), chunk_size)
        ]
        encoded = [
            token_id
            for encoding in tokenizer.encode_batch(chunks)
            for token_id in encoding.ids
        ]
        for i in range(0, len(encoded) - max_length, stride):
            self.input_ids.append(encoded[i : i + max_length])
            self.target_ids.append(encoded[i + 1 : i + max_length + 1])

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index: int):
        return (
            torch.tensor(self.input_ids[index], dtype=torch.long),
            torch.tensor(self.target_ids[index], dtype=torch.long),
        )


def calc_loss(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: Model,
    device: torch.device,
):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)  # [batch_size, context_length]

    with torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(input_batch)  # [batch_size, context_length, vocab_size]
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten()
        )
    return loss


def calc_loss_data_loader(
    data_loader: DataLoader, 
    model: Model, 
    device: torch.device, 
    num_batches: int | None
):
    total_loss: float = 0
    if not num_batches:
        num_batches = len(data_loader)

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i > num_batches:
            break
        loss = calc_loss(input_batch, target_batch, model, device)
        total_loss += loss.item()

    return total_loss / num_batches

def model_eval(
        data_loader_train: DataLoader, 
        data_loader_val: DataLoader, 
        model: Model, 
        device: torch.device
) -> tuple[float, float]:
    with torch.no_grad():
        train_loss = calc_loss_data_loader(
            data_loader_train, model, device, 20
        )
        val_loss = calc_loss_data_loader(data_loader_val, model, device, 20)
        return (train_loss, val_loss)

def train(
    data_loader_train: DataLoader, 
    data_loader_val:DataLoader, 
    model: Model, optimizer, 
    device: torch.device
):
    current_step = 0
    best_loss = 999
    regression_counter = 0
    for epoch in range(50):
        model.train()
        for input_batch, target_batch in data_loader_train:
            optimizer.zero_grad()
            loss = calc_loss(
                input_batch=input_batch,
                target_batch=target_batch,
                model=model,
                device=device,
            )
            print(f"{epoch}-{current_step}: {loss}")
            loss.backward()
            optimizer.step()

            current_step += 1
            if current_step % 500 == 0:
                model.eval()
                train_loss, val_loss = model_eval(
                    data_loader_train,
                    data_loader_val,
                    model,
                    device
                )
                print(
                    f"""
                    epoch: {epoch}
                    step: {current_step}\n
                    training loss:\t{train_loss}\n
                    val loss:\t{val_loss}"""
                )
                if val_loss < best_loss:
                    best_loss = val_loss
                    torch.save(model, "data/checkpoints/checkpoint.pt")
                else:
                    regression_counter += 1
                    if regression_counter >= 4:
                        return

def main() -> None:
    device = torch.device("cuda")

    tokenizer = Tokenizer.from_file("data/processed/tokenizer.json")
    data_text = ""
    with open("data/processed/dataset.txt") as f:
        data_text = f.read()

    conf = configparser.ConfigParser()
    conf.read("data/config.ini")
    embedding_dim = conf.getint("Model", "embedding_dim")
    context_length = conf.getint("Model", "context_length")
    attention_heads = conf.getint("Model", "attention_heads")
    depth = conf.getint("Model", "depth")
    dropout = conf.getfloat("Model", "dropout")

    model = Model(
        tokenizer.get_vocab_size(),
        embedding_dim,
        context_length,
        attention_heads,
        depth,
        dropout,
    ).to(device)

    data_text_lines = data_text.splitlines()
    train_ratio = 0.9
    split_index = int(len(data_text_lines) * train_ratio)
    data_text_train = "\n".join(data_text_lines[:split_index])
    data_text_val = "\n".join(data_text_lines[split_index:])

    dataset_train = RapDataset(
        data_text_train, tokenizer, context_length, context_length // 2
    )
    dataset_val = RapDataset(
        data_text_val, tokenizer, context_length, context_length // 2
    )
    data_loader_train = DataLoader(
        dataset_train, batch_size=80, shuffle=True, drop_last=True
    )
    data_loader_val = DataLoader(
        dataset_val, batch_size=80, shuffle=True, drop_last=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.1)
    train(data_loader_train, data_loader_val, model, optimizer, device)
