from collections.abc import Iterator
from pathlib import Path

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    processors,
    trainers,
)

LYRICS_PATH = "data/lyrics"
PROCESSED_PATH = "data/processed"
VOCAB_SIZE = 8192

def read_data(path: Path) -> list[str]:
    return [
        file.read_text()
        for file in path.iterdir()
        if file.is_file()
    ]

def train_bpe(
    corpus: Iterator[str],
    output_path: Path,
    vocab_size: int = 8192,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<|pad|>", "<|bos|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    tokenizer.save(str(output_path))
    return tokenizer

def main() -> None:
    lyrics = read_data(Path(LYRICS_PATH))
    tokenizer = train_bpe(iter(lyrics), Path(f"{PROCESSED_PATH}/tokenizer.json"), VOCAB_SIZE)

    encoded = tokenizer.encode("Cześć halo")
    print("Dekodowanie:", tokenizer.decode(encoded.ids))
