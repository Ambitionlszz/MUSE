"""Controlled long-ESU switches on the exact official MUSE background."""
import torch

from .model import MUSE_DIN
from utils.utils import clip_prop, get_cosine

VARIANTS = {
    "ta_only": ("target", False),
    "simtier_only": (None, True),
    "ta_simtier": ("target", True),
    "sa_ta_only": ("semantic", False),
    "sa_ta_simtier": ("semantic", True),
}
LABELS = {"ta_only": "Target Attention Only", "simtier_only": "SimTier Only",
          "ta_simtier": "Target Attention + SimTier", "sa_ta_only": "SA-TA Only", "sa_ta_simtier": "SA-TA + SimTier"}


class ESUMUSE(MUSE_DIN):
    def __init__(self, args, D=16, RT_STEPS=50, UNI_STEPS=50):
        # Initialize every template weight in the official order for every variant.
        super().__init__(args, D, RT_STEPS, UNI_STEPS)
        self.variant = args["esu_variant"]
        self.attention_kind, self.long_tier = VARIANTS[self.variant]
        if self.attention_kind != "semantic":
            self.uni_att_v2.attn_score_cross = False
            self.uni_att_v2.cosine_tau1.requires_grad_(False)
            self.uni_att_v2.cosine_tau2.requires_grad_(False)
        if self.attention_kind is None:
            self.uni_att_v2.requires_grad_(False)
        if not self.long_tier:
            self.all_seq_image_res.module_lists[1].requires_grad_(False)

    def forward(self, user_embs, ad_embs, uni_seq_embs, short_seq_fn, label):
        target_content = ad_embs[-1].reshape(-1, 1, 128)
        ad_embs = ad_embs[:-1]
        short_cosine = get_cosine(target_content, short_seq_fn[-1], steps=self.RT_STEPS, indicator=None, n_dim=128)
        short_tier = self.all_seq_image_res.module_lists[0](short_cosine)
        need_long_cosine = self.long_tier or self.attention_kind == "semantic"
        long_cosine = get_cosine(target_content, uni_seq_embs[-1], steps=self.UNI_STEPS, indicator=None, n_dim=128) if need_long_cosine else None
        long_tier = self.all_seq_image_res.module_lists[1](long_cosine) if self.long_tier else torch.zeros_like(short_tier)
        short_ids = torch.cat([short_seq_fn[k].reshape(-1, self.RT_STEPS, self.D) for k in range(2)], dim=2)
        long_ids = torch.cat([uni_seq_embs[k].reshape(-1, self.UNI_STEPS, self.D) for k in range(2)], dim=2)
        target = torch.cat(ad_embs[:2], dim=1).reshape(-1, 1, 2 * self.D)
        short_attention = self.realtime_att(target, short_ids)
        if self.attention_kind is None:
            long_attention = torch.zeros_like(short_attention)
        else:
            semantic = [long_cosine] if self.attention_kind == "semantic" else None
            long_attention = self.uni_att_v2(target, long_ids, mm_cosine=semantic)
        features = torch.cat([short_attention, long_attention, long_ids.mean(1), short_ids.mean(1),
                              torch.cat(ad_embs, 1), torch.cat(user_embs, 1), short_tier, long_tier], dim=1)
        scores = self.fc_tower(features)
        probability = clip_prop(scores.softmax(-1) + 0.0000001)
        loss = -(probability.log() * label).sum(1, keepdim=True).mean(0)
        if self.use_aux_loss:
            raise ValueError("ESU ablations retain the main-experiment auxiliary-loss-disabled protocol")
        return loss, probability
