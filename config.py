"""
Central config for the Image Captioning VLM (Transformer version).
Adjust the paths in Section 1 once you have the real dataset downloaded.
"""

import torch

# ---------------------------------------------------------------------------
# 1. PATHS  (EDIT THESE to match your actual downloaded dataset)
# ---------------------------------------------------------------------------
TRAIN_IMAGES_DIR = "./train_images"      # extracted from train_images.zip
TEST_IMAGES_DIR = "./test_images"        # extracted from test_images.zip

# Actual CSV format (long form, one row per caption), columns: image,caption
#   image,caption
#   train_000001.jpg,A child is climbing into a wooden building.
#   train_000001.jpg,A little girl is climbing up a set of stairs.
#   ...
TRAIN_CAPTIONS_CSV = "./train_captions.csv"

SUBMISSION_OUTPUT_CSV = "./predictions/submission.csv"
CHECKPOINT_DIR = "./checkpoints"

# ---------------------------------------------------------------------------
# 2. VOCAB / TOKENS
# ---------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
START_TOKEN = "<start>"
END_TOKEN = "<end>"
UNK_TOKEN = "<unk>"
MIN_WORD_FREQ = 2          # words appearing fewer times than this become <unk>
MAX_CAPTION_LEN = 30        # max tokens per caption (including <start>/<end>)

# ---------------------------------------------------------------------------
# 3. CNN ENCODER
# ---------------------------------------------------------------------------
CNN_BACKBONE = "efficientnet_b0"   # or "mobilenet_v3_small" / "mobilenet_v2"
CNN_PRETRAINED = True
CNN_FREEZE = True                   # freeze backbone weights initially
IMAGE_SIZE = 224                    # input resolution for the CNN

# ---------------------------------------------------------------------------
# 4. TRANSFORMER MODEL
# ---------------------------------------------------------------------------
D_MODEL = 256           # embedding dimension used throughout
NUM_ENCODER_LAYERS = 4  # <= 4 per assignment rules
NUM_DECODER_LAYERS = 4  # <= 4 per assignment rules
NUM_HEADS = 8            # must divide D_MODEL evenly
FFN_DIM = 1024           # feed-forward hidden dimension
DROPOUT = 0.1

# ---------------------------------------------------------------------------
# 5. TRAINING
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
VAL_SPLIT = 0.1          # fraction of training data held out for local validation
NUM_WORKERS = 2
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# 6. INFERENCE
# ---------------------------------------------------------------------------
BEAM_SIZE = 3             # 1 = greedy decoding
MAX_GEN_LEN = 30
