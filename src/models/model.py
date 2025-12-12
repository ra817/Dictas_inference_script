import torch
from src.models.DinoV2.models.vision_transformer import vit_base
from src.models.dictionary import DictionaryModule
from src.models.dictas_dino import DictAS_DINO

def load_dictas_model(cfg, ckpt_path, device):
    print(device)
    dinov2 = vit_base(
        patch_size=14,
        img_size=518,
        block_chunks=0,      
        init_values=1e-5     
    ).to(device)
    dinov2.eval()
    for p in dinov2.parameters():
        p.requires_grad = False


    dictionary = DictionaryModule(
        cfg["Dictionary"]["feat_dim"],
        cfg["Dictionary"]["key_dim"],
        cfg["Dictionary"]["val_dim"],
        cfg["Dictionary"]["dict_size"]
    ).to(device)

    model = DictAS_DINO(dinov2, dictionary, cfg["model"]["layer_indices"], cfg["Dictionary"]["Top_k"], 
                        cfg["Dictionary"]["Lookup_Temp"]).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(checkpoint)

    print("\n Model loaded successfully with strict=False.")
    
    model.eval()
    return model
