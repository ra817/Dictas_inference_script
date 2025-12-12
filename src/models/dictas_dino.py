import torch
import torch.nn as nn
import torch.nn.functional as F


class DictAS_DINO(nn.Module):
    """DictA-S using a frozen DINOv2 encoder and learnable dictionary."""
    def __init__(self, dinov2_model, dictionary, layer_indices=[5, 11, 17, 23], top_k=5, lookup_temp=0.2):
        super().__init__()
        self.dinov2 = dinov2_model
        self.dictionary = dictionary
        self.layer_indices = layer_indices
        self.lookup = lookup_temp
        self.top_k = top_k


    @torch.no_grad()
    def forward(self, imgs):
        #Extract patch tokens
        with torch.no_grad():
            feats_all = self.dinov2.get_intermediate_layers(
                    imgs, n=self.layer_indices, reshape=False, return_class_token=False)
            feats_proc = [F.normalize(f, dim=-1) for f in feats_all]
            img_feats = torch.stack(feats_proc, dim=0).mean(0)           #average across n layers


        B, N, D = img_feats.shape
        img_feats_flat = img_feats.reshape(B * N, D)


        #Dictionary reconstruction
        #allowed = sorted([18, 80, 190, 199, 187, 129, 168, 122, 89, 155, 58])
        retrieved, _, overall_mean = self.dictionary.lookup(img_feats_flat, self.top_k, self.lookup)
        retrieved = retrieved.view(B, N, -1)


        #Patch reconstruction loss
        diff = (img_feats - retrieved).pow(2).sum(-1)
        print(diff.shape)
        print(diff.mean())
        return diff, overall_mean

