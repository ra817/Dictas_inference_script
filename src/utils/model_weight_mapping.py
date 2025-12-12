import torch

def extract_rfdetr_vit_backbone(sd):
    """
    Extract only the ViT backbone weights from RF-DETR model state_dict.
    """
    vit_sd = {}
    prefix = "backbone.0.encoder.encoder."
    for k, v in sd.items():
        if k.startswith(prefix):
            new_k = k.replace(prefix, "")
            vit_sd[new_k] = v
    return vit_sd


def map_rfdetr_to_dinov2_keys(rk):
    """
    Convert HuggingFace ViT key (RF-DETR) → DinoV2 key naming.
    """

    # -----------------------------
    # Embeddings
    # -----------------------------
    if rk == "embeddings.cls_token":
        return "cls_token"
    if rk == "embeddings.position_embeddings":
        return "pos_embed"
    if rk.startswith("embeddings.patch_embeddings.projection."):
        return rk.replace(
            "embeddings.patch_embeddings.projection.",
            "patch_embed.proj."
        )

    # -----------------------------
    # Transformer Encoder Blocks
    # encoder.layer.X.*
    # -----------------------------
    if rk.startswith("encoder.layer."):
        parts = rk.split(".")
        layer = parts[2]
        rest = ".".join(parts[3:])

        # Attention
        rest = rest.replace("attention.attention.query", "attn.query")
        rest = rest.replace("attention.attention.key", "attn.key")
        rest = rest.replace("attention.attention.value", "attn.value")
        rest = rest.replace("attention.output.dense", "attn.proj")

        # LayerNorms
        rest = rest.replace("norm1", "norm1")
        rest = rest.replace("norm2", "norm2")

        # MLP
        rest = rest.replace("mlp.fc1", "mlp.fc1")
        rest = rest.replace("mlp.fc2", "mlp.fc2")

        return f"blocks.{layer}.{rest}"

    # -----------------------------
    # Final output norm
    # -----------------------------
    if rk.startswith("layernorm."):
        return "norm." + rk.split(".", 1)[1]

    return None


def convert_rfdetrvit_to_dinov2(rfdetr_sd):
    """
    Apply mapping to all backbone weights.
    """
    dinov2_sd = {}
    for rk, rv in rfdetr_sd.items():
        dk = map_rfdetr_to_dinov2_keys(rk)
        if dk is not None:
            dinov2_sd[dk] = rv
    return dinov2_sd
