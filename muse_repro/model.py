"""Use the upstream network/search unchanged; replace transient full-table copies."""
import sys

import numpy as np
import torch

from .common import ROOT

sys.path.insert(0, str(ROOT / "vendor/MUSE"))
from model.base_model.feature_embedding import FeatureEmbeddingDict
from model.muse import MUSE_DIN
from trainer import FEATURE_BLOCKS, Trainer, transfer_embedding_to_blocks


class MappedEmbedding(FeatureEmbeddingDict):
    def __init__(self, *args, defer_cuda=False, **kwargs):
        self.defer_cuda = defer_cuda
        super().__init__(*args, **kwargs)

    def load_feature_map(self, feature_map_dir, loaded_feature_map=None):
        self.feature_maps = {}
        for column in self.embedding_columns:
            suffix = "_p90" if self.item_id_p90 and column == "150_2_180" else ""
            self.feature_maps[column] = np.load(f"{feature_map_dir}/{column}_sorted_map{suffix}.npy", mmap_mode="r")

    def create_scl_embedding_table(self, scl_emb_key_dir, scl_emb_value_dir, loaded_scl_emb=None):
        self.scl_embedding_table["keys"] = np.load(scl_emb_key_dir, mmap_mode="r")
        self.scl_embedding_table["values"] = np.load(scl_emb_value_dir, mmap_mode="r")

    def move_feature_map_to_cuda(self, feature_map_on_cuda, scl_emb_on_cuda):
        if self.defer_cuda:
            return
        if not feature_map_on_cuda or not scl_emb_on_cuda:
            raise ValueError("This bounded loader requires official CUDA map/SCL placement")
        for column, values in self.feature_maps.items():
            self.feature_maps[column] = torch.tensor(values, device=self.device)
        self.scl_embedding_table["keys"] = torch.tensor(self.scl_embedding_table["keys"], device=self.device)
        source = self.scl_embedding_table["values"]
        values = torch.empty((len(source) + 1, source.shape[1]), dtype=torch.int8, device=self.device)
        values[0].zero_()
        for start in range(0, len(source), 262144):
            block = np.array(source[start:start + 262144], copy=True)
            values[start + 1:start + 1 + len(block)].copy_(torch.from_numpy(block))
        self.scl_embedding_table["values"] = values
        self.feature_map_on_cuda = True
        self.scl_emb_on_cuda = True


class UpstreamForward:
    # Only use the upstream transformation/retrieval; optimization and metrics live outside it.
    transform_batch = Trainer.transform_batch
    apply_general_search = Trainer.apply_general_search

    def __init__(self, args, sparse_model, dense_model):
        self.args = args
        self.sparse_model = sparse_model
        self.dense_model = dense_model
        self.world_size = 1

    def __call__(self, raw_batch):
        batch = {key: value.to("cuda:0") for key, value in raw_batch.items()}
        label = batch.pop("label")
        batch = self.transform_batch(batch)
        batch, embeddings = self.apply_general_search(batch, keep_top=self.args["keep_top"])
        embeddings.update(self.sparse_model(batch))
        blocks = transfer_embedding_to_blocks(embeddings, FEATURE_BLOCKS)
        return self.dense_model(user_embs=blocks["user"], ad_embs=blocks["ad"], uni_seq_embs=blocks["uni_seq_fn"], short_seq_fn=blocks["short_seq_fn"], label=label)


class DIENEmbedding(MappedEmbedding):
    def create_scl_embedding_table(self, *args, **kwargs):
        # DIEN uses ID/category embeddings, without the MUSE multimodal branches.
        pass

    def move_feature_map_to_cuda(self, feature_map_on_cuda, scl_emb_on_cuda):
        if self.defer_cuda:
            return
        from .dien_data import ensure_catalog
        for column, values in self.feature_maps.items():
            self.feature_maps[column] = torch.tensor(values, device=self.device)
        catalog = ensure_catalog()
        source = np.load(catalog["path"], mmap_mode="r")
        self.negative_pairs = torch.empty((catalog["pairs"], 2), dtype=torch.int32, device=self.device)
        for start in range(0, catalog["pairs"], 262144):
            end = min(start + 262144, catalog["pairs"])
            self.negative_pairs[start:end].copy_(torch.from_numpy(np.array(source[start:end], copy=True)))
        self.feature_map_on_cuda = True


def create_models(config, prepare_only=False):
    is_dien = config["method"] == "dien"
    embedding_class = DIENEmbedding if is_dien else MappedEmbedding
    if is_dien:
        from .dien import DIEN, DIENForward
        from .dien_data import ensure_catalog
        ensure_catalog()
    embedding = embedding_class(dim=config["embedding_dim"], feature_map_dir=str(ROOT / "data/taobao-mm/feature_map"), device=0, world_size=1,
                                item_id_p90=True, scl_emb_p90=True, feature_map_on_cuda=True, scl_emb_on_cuda=True, defer_cuda=prepare_only)
    if config.get("esu_variant"):
        from .ablation import ESUMUSE
        dense = ESUMUSE(args=config, D=config["embedding_dim"], UNI_STEPS=config["keep_top"])
    else:
        dense = DIEN(dim=config["embedding_dim"], auxiliary_weight=config["dien_auxiliary_weight"]) if is_dien else MUSE_DIN(args=config, D=config["embedding_dim"], UNI_STEPS=config["keep_top"])
    if not prepare_only:
        embedding.to("cuda:0")
        dense.to("cuda:0")
    forward_class = DIENForward if is_dien else UpstreamForward
    return embedding, dense, forward_class(config, embedding, dense)


