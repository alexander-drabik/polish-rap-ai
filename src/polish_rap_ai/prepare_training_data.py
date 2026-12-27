import configparser
import json
import re
from collections.abc import Iterator
from pathlib import Path

import polars as pl
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

LYRICS_PATH = "data/lyrics"
PROCESSED_PATH = "data/processed"

TAG_MAP = {
    "refren": "<|chorus|>",
    "chorus": "<|chorus|>",
    "hook": "<|chorus|>",
    "ref": "<|chorus|>",      
    "zwrotka": "<|verse|>",
    "verse": "<|verse|>",
    "zwortka": "<|verse|>",  
    "zwotka": "<|verse|>",
    "intro": "<|intro|>",
    "wstęp": "<|intro|>",
    "pre-intro": "<|intro|>",
    "outro": "<|outro|>",
    "pre-outro": "<|outro|>",
    "mostek": "<|bridge|>",
    "bridge": "<|bridge|>",

    "przejście": "<|bridge|>",
    "break": "<|bridge|>",
    "breakdown": "<|bridge|>",
    "część i": "<|bridge|>",
    "część ii": "<|bridge|>",
    "część iii": "<|bridge|>",

    "przedrefren": "<|pre_chorus|>",
    "przed-refren": "<|pre_chorus|>",
    "pre-chorus": "<|pre_chorus|>",
    "pre-refren": "<|pre_chorus|>",
    "pre-refen": "<|pre_chorus|>",
    "prehook": "<|pre_chorus|>",
    "pre-hook": "<|pre_chorus|>",

    "zarefren": "<|post_chorus|>",
    "post-chorus": "<|post_chorus|>",
    "post-refren": "<|post_chorus|>",
    "po refrenie": "<|post_chorus|>",

    "interludium": "<|interlude|>",
    "interlude": "<|interlude|>",
    "interluda": "<|interlude|>",
    "intermedium": "<|interlude|>",
    "przerwa": "<|interlude|>",
    "przerywnik": "<|interlude|>",
}

DROP_KEYS = {
    "producer tag",
    "tag producencki",
    "tag",
    "produkcja",
    "producent",
    "x2",
    "cuty",
    "scratche",
    "skrecze",
    "sampel",
    "samples",
}

DROP_PREFIXES = ("tekst ", "teksty ", "tekst/")

DROP_KEYS = {
    "producer tag",
    "tag producencki",
    "tag",
    "produkcja",
    "producent",
    "x2",
    "cuty",
    "scratche",
    "skrecze",
    "sampel",
    "samples",
}

BRACKET_RE = re.compile(r"\[([^\]\n]+)\]")

def read_data(path: Path) -> pl.DataFrame:
    data = [
        json.loads(file.read_text())
        for file in path.iterdir()
        if file.is_file()
    ]
    return pl.DataFrame(data)


def train_bpe(
    corpus: Iterator[str],
    output_path: Path,
    vocab_size: int,
    min_frequency: int = 2,
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.normalizer = normalizers.NFC()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(set(TAG_MAP.values())) + ["<|title|>", "<|bos|>", "<|eos|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    tokenizer.save(str(output_path))
    return tokenizer

def replace_section_tags(text: str) -> str:
    def _replace(match: re.Match) -> str:
        raw = match.group(1).strip()

        if raw.lower().startswith(DROP_PREFIXES):
            return ""

        # 1. Replace everything after ':' in tags
        head = re.split(r"[:(,/;]", raw, maxsplit=1)[0]
        # 2. Remove numbers before tags
        head = re.sub(r"^\d+\s+", "", head)
        # 3. Remove numbers after tags
        head = re.sub(r"\s+(?:x\s*\d+|\d+).*$", "", head, flags=re.IGNORECASE)
        key = head.strip(" .").lower()

        if key in DROP_KEYS:
            return ""
        return TAG_MAP.get(key, match.group(0))

    cleaned = BRACKET_RE.sub(_replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"(?m)^[ \t]+|[ \t]+$", "", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    return cleaned.strip()

def main() -> None:
    artist_df = read_data(Path(LYRICS_PATH))
    songs_df = artist_df.select('songs').explode('songs').unnest('songs').unnest('stats')

    # Clean dataset
    songs_cleaned = (songs_df
        .filter(pl.col('language') == 'pl')
        #.filter(pl.col('pageviews') > 500)
        .filter(pl.col('lyrics').str.len_chars() > 100)
        .with_columns(
            pl.col('lyrics')
            .map_elements(replace_section_tags, return_dtype=pl.String)
            .alias('lyrics')
        )
    )

    full_text: str = (songs_cleaned
        .select(
            (pl.lit("<|bos|>\n<|title|> ") + pl.col("title") + pl.lit("\n") + pl.col("lyrics") + pl.lit("\n<|eos|>"))
            .drop_nulls()
            .str.join("\n")
        )
        .item()
    )

    with open(f"{PROCESSED_PATH}/dataset.txt", mode="w") as f:
        f.write(full_text)

    conf = configparser.ConfigParser()
    conf.read("data/config.ini")
    vocab_size = conf.getint("Tokenizer", "vocab_size")

    train_bpe(
        iter(full_text.splitlines()),
        Path(f"{PROCESSED_PATH}/tokenizer.json"),
        vocab_size=vocab_size,
    )
