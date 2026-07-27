"""
Configuration du projet JobExperiencePredictor-BERT
"""

from pathlib import Path
import torch

# ==============================================================================
# CHEMINS DU PROJET
# ==============================================================================

# Racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Données
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "fake_job_postings 2.csv"

# Modèles sauvegardés
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "bert_classifier.pth"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
TOKENIZER_PATH = MODEL_DIR / "tokenizer"

# ==============================================================================
# MODELE BERT
# ==============================================================================

# Tu peux remplacer par :
# bert-base-cased
# distilbert-base-uncased
# roberta-base

PRETRAINED_MODEL_NAME = "bert-base-uncased"

# ==============================================================================
# ENTRAINEMENT
# ==============================================================================

MAX_LENGTH = 256

BATCH_SIZE = 16

EPOCHS = 3

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

RANDOM_STATE = 42

TEST_SIZE = 0.2

VALIDATION_SIZE = 0.1

# ==============================================================================
# DEVICE
# ==============================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==============================================================================
# DATALOADER
# ==============================================================================

NUM_WORKERS = 2

PIN_MEMORY = torch.cuda.is_available()

# ==============================================================================
# COLONNES DU DATASET
# ==============================================================================

TEXT_COLUMN = "description"

LABEL_COLUMN = "required_experience"

# ==============================================================================
# EARLY STOPPING
# ==============================================================================

USE_EARLY_STOPPING = True

PATIENCE = 2

# ==============================================================================
# LOGS
# ==============================================================================

PRINT_EVERY = 10

SAVE_BEST_MODEL = True

# ==============================================================================
# REPRODUCTIBILITE
# ==============================================================================

SEED = 42

# ==============================================================================
# CREATION AUTOMATIQUE DES DOSSIERS
# ==============================================================================

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# WEIGHTS & BIASES
# ==============================================================================

USE_WANDB = True

WANDB_PROJECT = "JobExperiencePredictor"

WANDB_ENTITY = None      # ton username W&B

WANDB_RUN_NAME = "bert-base-uncased"

WANDB_TAGS = [
    "bert",
    "classification",
    "pytorch",
    "transformers"
]