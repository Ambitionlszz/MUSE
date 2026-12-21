"""PyTorch DIEN with the author's attention-modulated retention gate and aux loss.

Reference: mouna99/dien @ 1f314d16aa1700ee02777e6163fb8ca94e3d2810.
Dataset/framework adaptations are recorded in docs/METHODS.md.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Dice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.normalization = nn.BatchNorm1d(width, affine=False, eps=1e-8)
        self.alpha = nn.Parameter(torch.zeros(width))

    def forward(self, value):
        # The configured batches contain multiple rows; keep singleton tails valid.
        if self.training and len(value) == 1:
            normalized = F.batch_norm(value, self.normalization.running_mean, self.normalization.running_var, training=False, eps=1e-8)
        else:
            normalized = self.normalization(value)
        probability = torch.sigmoid(normalized)
        return probability * value + (1 - probability) * self.alpha * value


class AUGRUCell(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gates = nn.Linear(2 * width, 2 * width)
        self.candidate = nn.Linear(2 * width, width)
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.ones_(self.gates.bias)
        nn.init.xavier_uniform_(self.candidate.weight)
        nn.init.zeros_(self.candidate.bias)

    def forward(self, value, state, attention):
        reset, retention = torch.sigmoid(self.gates(torch.cat((value, state), -1))).chunk(2, -1)
        candidate = torch.tanh(self.candidate(torch.cat((value, reset * state), -1)))
        # Match VecAttGRUCell.call in the author reference, including its convention.
        retention = (1 - attention) * retention
        return retention * state + (1 - retention) * candidate


def sample_negative_pairs(pool, positive_items):
    if len(pool) < 2:
        raise ValueError("Negative population is empty")
    indices = torch.randint(len(pool), positive_items.shape, device=positive_items.device)
    pairs = pool[indices]
    for _ in range(8):
        collision = pairs[..., 0] == positive_items
        if not collision.any():
            break
        replacements = pool[torch.randint(len(pool), (int(collision.sum()),), device=positive_items.device)]
        pairs[collision] = replacements
    return pairs, pairs[..., 0] != positive_items


def compact_histories(items, categories):
    """Preserve chronology while converting loader left padding to packed-RNN input."""
    mask = items != 0
    lengths = mask.sum(1)
    positions = mask.long().cumsum(1) - 1
    rows = torch.arange(len(items))[:, None].expand_as(items)
    compact_items = torch.zeros_like(items)
    compact_categories = torch.zeros_like(categories)
    compact_items[rows[mask], positions[mask]] = items[mask]
    compact_categories[rows[mask], positions[mask]] = categories[mask]
    return compact_items, compact_categories, lengths


class DIEN(nn.Module):
    def __init__(self, dim=16, auxiliary_weight=1.0):
        super().__init__()
        width = 2 * dim
        self.width = width
        self.auxiliary_weight = auxiliary_weight
        self.extractor = nn.GRU(width, width, batch_first=True)
        self.query = nn.Sequential(nn.Linear(width, width), nn.PReLU(width))
        self.attention = nn.Sequential(nn.Linear(4 * width, 80), nn.Sigmoid(), nn.Linear(80, 40), nn.Sigmoid(), nn.Linear(40, 1))
        self.evolution = AUGRUCell(width)
        static_width = 7 * dim + 3 * (dim // 2)
        classifier_width = static_width + 3 * width
        self.classifier = nn.Sequential(nn.BatchNorm1d(classifier_width), nn.Linear(classifier_width, 200), Dice(200),
                                        nn.Linear(200, 80), Dice(80), nn.Linear(80, 2))
        self.auxiliary = nn.Sequential(nn.BatchNorm1d(2 * width), nn.Linear(2 * width, 100), nn.Sigmoid(),
                                       nn.Linear(100, 50), nn.Sigmoid(), nn.Linear(50, 2))

    def forward(self, static, target, history, lengths, label, negative=None, negative_valid=None):
        steps = history.shape[1]
        valid = torch.arange(steps, device=history.device)[None, :] < lengths.to(history.device)[:, None]
        history = history * valid[..., None]
        packed = pack_padded_sequence(history, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        packed_interests, _ = self.extractor(packed)
        interests, _ = pad_packed_sequence(packed_interests, batch_first=True, total_length=steps)
        interests = interests * valid[..., None]
        query = self.query(target)[:, None, :].expand_as(interests)
        logits = self.attention(torch.cat((query, interests, query - interests, query * interests), -1)).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e9)
        attention = logits.softmax(-1) * valid
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        state = torch.zeros_like(target)
        for index in range(steps):
            evolved = self.evolution(interests[:, index], state, attention[:, index:index + 1])
            state = torch.where(valid[:, index:index + 1], evolved, state)
        summed = history.sum(1)
        features = torch.cat((static, summed, target * summed, state), -1)
        if self.training and len(features) == 1:
            features = F.batch_norm(features, self.classifier[0].running_mean, self.classifier[0].running_var,
                                    self.classifier[0].weight, self.classifier[0].bias, training=False)
            scores = self.classifier[1:](features)
        else:
            scores = self.classifier(features)
        ctr_loss = F.cross_entropy(scores, label.argmax(-1))
        auxiliary = scores.sum() * 0
        if self.training:
            if negative is None or negative_valid is None:
                raise ValueError("DIEN training must include next-item negative samples")
            shape = (len(history), steps - 1, 2)
            positive_logits = self.auxiliary(torch.cat((interests[:, :-1], history[:, 1:]), -1).reshape(-1, 2 * self.width)).reshape(shape)
            negative_logits = self.auxiliary(torch.cat((interests[:, :-1], negative[:, 1:]), -1).reshape(-1, 2 * self.width)).reshape(shape)
            pair_valid = valid[:, :-1] & valid[:, 1:] & negative_valid[:, 1:]
            positive_loss = -F.log_softmax(positive_logits, -1)[..., 0]
            negative_loss = -F.log_softmax(negative_logits, -1)[..., 1]
            auxiliary = ((positive_loss + negative_loss) * pair_valid).mean()
        return ctr_loss + self.auxiliary_weight * auxiliary, scores.softmax(-1)


class DIENForward:
    def __init__(self, config, embedding, dense):
        self.config, self.embedding, self.dense = config, embedding, dense

    def __call__(self, raw):
        steps = self.config["keep_top"]
        items, categories, lengths = compact_histories(raw["150_2_180"][:, -steps:], raw["151_2_180"][:, -steps:])
        device = next(self.dense.parameters()).device
        scalar_names = ("129_1", "130_1", "130_2", "130_3", "130_4", "130_5", "205", "206", "213", "214")
        batch = {name: raw[name].to(device) for name in scalar_names}
        batch.update({"150_2_180": items.to(device), "151_2_180": categories.to(device)})
        embedded = self.embedding(batch)
        static = torch.cat([embedded[name] for name in scalar_names], -1)
        target = torch.cat((embedded["205"], embedded["206"]), -1)
        history = torch.cat((embedded["150_2_180"], embedded["151_2_180"]), -1)
        negative, negative_valid = None, None
        if self.dense.training:
            mapped = self.embedding.lookup("150_2_180", batch["150_2_180"])
            pairs, negative_valid = sample_negative_pairs(self.embedding.negative_pairs, mapped)
            negative = torch.cat((self.embedding.embedding_layers["150_2_180"](pairs[..., 0]),
                                  self.embedding.embedding_layers["151_2_180"](pairs[..., 1])), -1)
        return self.dense(static, target, history, lengths, raw["label"].to(device), negative, negative_valid)
