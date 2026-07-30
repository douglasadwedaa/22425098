# kaggle Image Captioning VLM (Transformer)

## Setup
1. Extract `train_images.zip` -> `./train_images/`
2. Extract `test_images.zip` -> `./test_images/`
3. Place `train_captions.csv` in this folder
4. `pip install torch torchvision pandas pillow numpy`

## Run
```
python train.py     # trains and saves checkpoints/best_model.pt
python infer.py      # writes predictions/submission.csv
```

## Structure
- config.py            - all paths and hyperparameters
- data/vocab.py          - vocabulary build/encode/decode
- data/dataset.py         - PyTorch Dataset + DataLoader, augmentation
- models/cnn_encoder.py    - EfficientNetB0/MobileNet wrapper
- models/transformer_core.py - MHA, positional encoding, FFN (from scratch)
- models/transformer.py       - Encoder/Decoder layers + stacks
- models/captioner.py          - full VLM, forward + greedy generation
- train.py                       - training loop
- infer.py                        - inference -> submission.csv
