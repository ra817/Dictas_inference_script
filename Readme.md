litserve: its a lightweight serving framework for the pytorch models 


Model loaded successfully with strict=False.
Model loaded in 1.24 seconds
[Timing] DINOv2 feature extraction: 0.195863 seconds
[Timing] Dictionary lookup:         0.042544 seconds
Saved heatmap to: results/V1/251_heatmap.png
Saved anomaly result to: results/V1/251_anomaly.png
Inference completed in 0.49 seconds (excluding model load time)
Total script runtime: 1.73 seconds


[Timing] DINOv2 feature extraction: 0.010531 seconds
[Timing] Dictionary lookup:         0.000171 seconds



=========== BEST HYPERPARAMETERS ===========
Best Precision: 0.2365 at threshold=0.8 IoU=0.1
Best Recall:    0.6881 at threshold=0.7 IoU=0.1
Best F1:        0.3291 at threshold=0.8 IoU=0.1
================================================


problem1;
the text data that is described in the PCB, the current model is treating it as anomaly
We  have used some of the data point with the textual description while fine tuning the model(lesser count image)

Many or all the images given used to have hole like structure 



Results:-
    baseline:
        Avg Precision: 0.32
        Avg Recall:    0.60

    V5:
        Avg Precision: 0.60
        Avg Recall:    0.75


pcb_arch=1, total images=12(patches count=16428)
New patch introduction for set3(zero shot)
TOTAL NORMAL PATCHES   = 15193
TOTAL ABNORMAL PATCHES = 1235

trained using 2500 samples taken from 12 images
Few shot result
TOTAL NORMAL PATCHES   = 16203
TOTAL ABNORMAL PATCHES = 225


Avg Precision: 0.3215
Avg Recall:    0.6063
Total TP=1456  Total FP=7494  Total FN=975


Running inference on single image: testing_data/img_1.png
[OK] Saved anomaly result: results/V6/img_1_anomaly.png
[OK] Saved smooth heatmap: results/V6/img_1_heatmap.png
TOTAL NORMAL PATCHES   = 1342
TOTAL ABNORMAL PATCHES = 27



[OK] Saved smooth heatmap: results/V7/patch_7_heatmap.png
TOTAL NORMAL PATCHES   = 12203
TOTAL ABNORMAL PATCHES = 118

Folder inference completed in 1.13 seconds
Total script runtime: 2.37 seconds


 # def lookup(self, q_feats, topk=5, temperature=0.15, split=4096):

    #     #Project and normalize queries
    #     q_proj = self.key_gen(q_feats)
    #     q = F.normalize(q_proj, dim=-1)

    #     #Normalize dictionary keys
    #     k = F.normalize(self.keys, dim=-1)

    #     #Split keys into 2 groups
    #     k1 = k[:split]      # baseline 4096
    #     k2 = k[split:]      # extended remainder

    #     #Similarity
    #     sim1 = torch.matmul(q, k1.T)   # (N, split)
    #     sim2 = torch.matmul(q, k2.T)   # (N, dict_size - split)

    #     # Top-k per group
    #     topk_vals1, topk_idx1 = sim1.topk(k=topk, dim=-1)
    #     topk_vals2, topk_idx2 = sim2.topk(k=topk, dim=-1)

    #     #Softmax weighting
    #     w1 = F.softmax(topk_vals1 / temperature, dim=-1)
    #     w2 = F.softmax(topk_vals2 / temperature, dim=-1)

    #     #Retrieve values
    #     v1 = self.values[:split][topk_idx1]      # (N, topk, C)
    #     v2 = self.values[split:][topk_idx2]      # (N, topk, C)

    #     #Weighted sum for each dictionary group
    #     retrieved1 = (w1.unsqueeze(-1) * v1).sum(dim=1)  # (N, C)
    #     retrieved2 = (w2.unsqueeze(-1) * v2).sum(dim=1)

    #     # max similarity per patch for each group
    #     max_sim1 = topk_vals1[:, 0]  # (N,)
    #     max_sim2 = topk_vals2[:, 0]  # (N,)

    #     # boolean mask: choose group 1 if its similarity is higher
    #     choose_g1 = max_sim1 > max_sim2  # (N,)

    #     # Prepare output
    #     retrieved = torch.zeros_like(retrieved1)

    #     # Select for each patch
    #     retrieved[choose_g1] = retrieved1[choose_g1]
    #     retrieved[~choose_g1] = retrieved2[~choose_g1]

    #     # Return per-patch retrieved vector + similarities
    #     return retrieved, (sim1, sim2)




Results:
baseline: 250 images(2,50,000) patches
overall mean:0.2774079144001007
TOTAL NORMAL PATCHES   = 289849
TOTAL ABNORMAL PATCHES = 4486


overall mean:0.12746506929397583
TOTAL NORMAL PATCHES   = 290396
TOTAL ABNORMAL PATCHES = 3939

