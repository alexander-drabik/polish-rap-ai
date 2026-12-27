import torch


class Attention(torch.nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        attention_dim: int,
        context_length: int,
        dropout: float,
        num_heads: int,
    ):
        super().__init__()
        self.attention_dim = attention_dim

        self.total_attention_dim = attention_dim * num_heads
        self.num_heads = num_heads

        self.w_query = torch.nn.Linear(embedding_dim, self.total_attention_dim)
        self.w_key = torch.nn.Linear(embedding_dim, self.total_attention_dim)
        self.w_value = torch.nn.Linear(embedding_dim, self.total_attention_dim)
        self.out_proj = torch.nn.Linear(
            self.total_attention_dim, self.total_attention_dim
        )
        self.dropout = torch.nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        queries, keys, values = self.w_query(x), self.w_key(x), self.w_value(x)

        # split embeddings per attention head
        queries = queries.view(
            batch_size, num_tokens, self.num_heads, self.attention_dim
        )
        keys = keys.view(batch_size, num_tokens, self.num_heads, self.attention_dim)
        values = values.view(batch_size, num_tokens, self.num_heads, self.attention_dim)

        # change num_tokens position, so that the attention vectors and tokens (parameters) are last
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        scores = queries @ keys.transpose(2, 3)  # transpose only parameters

        mask = self.mask[:num_tokens, :num_tokens]
        scores.masked_fill_(mask, -torch.inf)

        weights = torch.softmax(scores / keys.shape[-1] ** 0.5, -1)
        weights = self.dropout(weights)

        context_vector = weights @ values
        # concatenate all attention head results
        context_vector = (
            context_vector.transpose(1, 2)
            .contiguous()
            .view(batch_size, num_tokens, self.total_attention_dim)
        )

        # mix attention head information
        context_vector = self.out_proj(context_vector)

        return context_vector


class FeedForward(torch.nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, emb_dim * 4),
            torch.nn.GELU(),
            torch.nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(torch.nn.Module):
    def __init__(
        self, emb_dim: int, context_length: int, dropout: float, attention_heads: int
    ):
        super().__init__()
        self.layer_norm = torch.nn.LayerNorm(emb_dim)

        assert emb_dim % attention_heads == 0
        self.attention = Attention(
            emb_dim,
            emb_dim // attention_heads,
            context_length,
            dropout,
            attention_heads,
        )

        self.dropout = torch.nn.Dropout(dropout)

        self.layer_norm2 = torch.nn.LayerNorm(emb_dim)
        self.feed_forward = FeedForward(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.layer_norm(x)
        x = self.attention(x)
        x = self.dropout(x)

        x = x + shortcut
        shortcut = x

        x = self.layer_norm2(x)
        x = self.feed_forward(x)
        x = self.dropout(x)

        x = x + shortcut
        return x


class Model(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        context_length: int,
        attention_heads: int,
        depth: int,
        dropout: float,
    ):
        super().__init__()
        self.token_embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding_layer = torch.nn.Embedding(context_length, embedding_dim)
        self.dropout = torch.nn.Dropout(dropout)

        self.transformer_blocks = torch.nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim, context_length, dropout, attention_heads
                )
                for _ in range(depth)
            ]
        )
        self.layer_norm = torch.nn.LayerNorm(embedding_dim)
        self.output_layer = torch.nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        seq_len = input_tokens.shape[-1]

        token_embeddings = self.token_embedding_layer(input_tokens)
        pos_embeddings = self.pos_embedding_layer(
            torch.arange(seq_len, device=input_tokens.device)
        )
        input_embeddings = token_embeddings + pos_embeddings
        input_embeddings = self.dropout(input_embeddings)

        x = self.transformer_blocks(input_embeddings)
        x = self.layer_norm(x)

        logits = self.output_layer(x)
        return logits
