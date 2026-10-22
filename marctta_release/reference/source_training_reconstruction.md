# Source Training Protocol Reconstruction

Protocol recovery is **YES**. The tracked `src/table2_train_source.py` and archived `MOURUI/.../work/SicTTA_table2/table2_train_source.py` are byte-identical (SHA256 `0e54fcd7aa7e3324918aedfe81283b4385041ac6a73b0db4a70a33823f932933`). Repository history identifies the script at commit `7bb97225147175f33e019bdbe81939674a32c172`. Run configs, 200-row per-epoch logs, checkpoint records, and Adam optimizer states agree.

- Model: SicTTA 3-class 2D U-Net, channels 16/32/64/128/256, bilinear upsampling, dropout [0, 0, 0.3, 0.4, 0.5], 1,813,523 parameters. Initialization: normal, gain 0.02; no pretrained weights.
- Optimizer: Adam, LR 1e-3, betas (0.9, 0.999), weight decay 0. No LR schedule is applied by the external optimizer used for training.
- Training: batch 12, 200 epochs, DiceLoss(3), 320x320 deterministic preprocessing, no image augmentation, one optimizer update per batch.
- Data: source_train 208 (A81/B127), source_valid 52 (A20/B32), manifest hashes recorded in JSON. Training rebalances to 127 examples per domain (254/epoch).
- Selection: evaluate source-valid every epoch; select maximum `val_balanced_macro`. Seeds 1/2/3. No AMP; no gradient accumulation. CUDNN deterministic true, benchmark false.

Historical logs record PyTorch 2.2.2+cu121; the sanity run used `2.1.2+cu121`. This runtime difference is recorded.
