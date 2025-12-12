import torch
import torch.nn as nn
import torch.nn.functional as F



class DictionaryModule(nn.Module):
    def __init__(self, feat_dim=768, key_dim=768, val_dim=768, dict_size=256):
        super().__init__()

        #projection layers to convert backbone embedding space(img) to dict embedding space
        self.key_gen = nn.Sequential(
            nn.Linear(feat_dim, key_dim),
            nn.ReLU(),
            #nn.Dropout(0.1),               #dropout is added to off some of the neurons(to avoid model from generalizing)
            nn.Linear(key_dim, key_dim)
        )

        self.val_gen = nn.Sequential(
            nn.Linear(feat_dim, key_dim),
            nn.ReLU(),
            #nn.Dropout(0.1),
            nn.Linear(key_dim, val_dim)
        )

        #Dictionary as buffer (NO GRADIENTS)
        self.register_buffer("keys", torch.randn(dict_size, key_dim))
        self.register_buffer("values", torch.randn(dict_size, val_dim))

        # Proper initialization
        nn.init.normal_(self.keys, std=0.02)
        nn.init.normal_(self.values, std=0.02)

        # Normalize initial dictionary
        self.keys = F.normalize(self.keys, dim=-1)
        self.values = F.normalize(self.values, dim=-1)



    
    def lookup(self, q_feats, topk=5, temperature=0.15, allowed_keys=None):

        #projecting q_feats(output of dinoV2) into dict feature space
        q_proj = self.key_gen(q_feats)

        #Normalizing both query and key(dictionary)
        q = F.normalize(q_proj, dim=-1)
        k_full = F.normalize(self.keys, dim=-1)

        v_full = self.values

        #USE ONLY ALLOWED KEYS
        if allowed_keys is not None:
            allowed_keys = torch.tensor(allowed_keys, device=k_full.device, dtype=torch.long)

            k = k_full[allowed_keys]        
            v = v_full[allowed_keys]         
        else:
            k = k_full
            v = v_full


        #cosine similiarity to pick respective key-value for each patch
        sim = torch.matmul(q, k.T)

        #filtering TopK keys 
        topk_vals, topk_local_idx = sim.topk(k=topk, dim=-1)
        print(topk_vals.mean().item())

        #convert local indices: global dictionary indices
        if allowed_keys is not None:
            topk_idx = allowed_keys[topk_local_idx]
        else:
            topk_idx = topk_local_idx

        #weighted value retrieval
        weights = F.softmax(topk_vals / temperature, dim=-1)

        # v has shape (#allowed, D), topk_local_idx indexes correctly
        retrieved_vals = v[topk_local_idx]

        # retrieved: (num_patches, D)
        retrieved = (weights.unsqueeze(-1) * retrieved_vals).sum(dim=1)

        return retrieved, sim, 1





