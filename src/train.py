"""
train.py

Entraînement du modèle BERT pour prédire
le niveau d'expérience à partir de la description.
"""

import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss

from tqdm import tqdm

import wandb

from config import (
    DATASET_PATH,
    TEXT_COLUMN,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    PIN_MEMORY,
    USE_WANDB,
    WANDB_PROJECT,
    WANDB_ENTITY,
    WANDB_RUN_NAME,
    WANDB_TAGS,
    PRETRAINED_MODEL_NAME,
    MAX_LENGTH
)

from dataset import JobDataset
from model import BertJobClassifier

from utils import (
    save_label_encoder,
    print_model_info,
    set_seed
)

# ==============================================================================
# REPRODUCTIBILITE
# ==============================================================================

set_seed()

print("=" * 60)
print("Chargement du dataset...")
print("=" * 60)

# ==============================================================================
# CHARGEMENT DU CSV
# ==============================================================================

df = pd.read_csv(DATASET_PATH)

print(f"Nombre de lignes : {len(df)}")

# ==============================================================================
# NETTOYAGE
# ==============================================================================

# On conserve uniquement les colonnes utiles
df = df[[TEXT_COLUMN, LABEL_COLUMN]]

# Suppression des valeurs manquantes
df = df.dropna()

# Suppression des descriptions vides
df = df[df[TEXT_COLUMN].str.strip() != ""]

# Réinitialisation de l'index
df = df.reset_index(drop=True)

print(f"Nombre de lignes après nettoyage : {len(df)}")

# ==============================================================================
# ENCODAGE DES LABELS
# ==============================================================================

label_encoder = LabelEncoder()

df[LABEL_COLUMN] = label_encoder.fit_transform(
    df[LABEL_COLUMN]
)

save_label_encoder(label_encoder)

num_classes = len(label_encoder.classes_)

print("\nClasses détectées :")

for idx, label in enumerate(label_encoder.classes_):
    print(f"{idx} -> {label}")

# ==============================================================================
# TRAIN / TEST SPLIT
# ==============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    df[TEXT_COLUMN],
    df[LABEL_COLUMN],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df[LABEL_COLUMN]
)

print("\nTrain :", len(X_train))
print("Test  :", len(X_test))

# ==============================================================================
# DATASETS
# ==============================================================================

train_dataset = JobDataset(
    texts=X_train.tolist(),
    labels=y_train.tolist()
)

test_dataset = JobDataset(
    texts=X_test.tolist(),
    labels=y_test.tolist()
)

# ==============================================================================
# DATALOADERS
# ==============================================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
)

print("\nDataLoaders créés.")

# ==============================================================================
# MODELE
# ==============================================================================

model = BertJobClassifier(
    num_classes=num_classes
)

model.to(DEVICE)

print_model_info(model)

# ==============================================================================
# CLASS WEIGHTS
# ==============================================================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=df[LABEL_COLUMN].unique(),
    y=df[LABEL_COLUMN]
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float
).to(DEVICE)

# ==============================================================================
# LOSS
# ==============================================================================

criterion = CrossEntropyLoss(
    weight=class_weights
)

# ==============================================================================
# OPTIMIZER
# ==============================================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("\nInitialisation terminée.")
print("=" * 60)

# ==============================================================================
# FONCTION D'ENTRAINEMENT
# ==============================================================================

def train_epoch(model, dataloader, optimizer, criterion, device):
    """
    Effectue une époque d'entraînement.

    Returns
    -------
    average_loss : float
    """

    model.train()

    total_loss = 0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=False
    )

    for batch in progress_bar:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["label"].to(device)

        # Remise à zéro des gradients
        optimizer.zero_grad()

        # Forward
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # Calcul de la perte
        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation
        loss.backward()

        # Mise à jour des poids
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = total_loss / len(dataloader)

    return average_loss


# ==============================================================================
# FONCTION D'EVALUATION
# ==============================================================================

def evaluate(model, dataloader, criterion, device):
    """
    Évalue le modèle.

    Returns
    -------
    loss
    y_true
    y_pred
    """

    model.eval()

    total_loss = 0

    predictions = []

    true_labels = []

    with torch.no_grad():

        progress_bar = tqdm(
            dataloader,
            desc="Evaluation",
            leave=False
        )

        for batch in progress_bar:

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch["attention_mask"].to(device)

            token_type_ids = batch["token_type_ids"].to(device)

            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

            preds = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                preds.cpu().numpy()
            )

            true_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(dataloader)

    return (
        average_loss,
        true_labels,
        predictions
    )


# ==============================================================================
# WEIGHTS & BIASES
# ==============================================================================

def init_wandb():

    if not USE_WANDB:
        return

    wandb.init(

        project=WANDB_PROJECT,

        entity=WANDB_ENTITY,

        name=WANDB_RUN_NAME,

        tags=WANDB_TAGS,

        config={

            "model": PRETRAINED_MODEL_NAME,

            "epochs": EPOCHS,

            "batch_size": BATCH_SIZE,

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "max_length": MAX_LENGTH,

            "optimizer": "AdamW",

            "loss": "CrossEntropyLoss",

            "device": str(DEVICE)

        }

    )

    # Suivre automatiquement les gradients et paramètres
    wandb.watch(
        model,
        criterion,
        log="all",
        log_freq=100
    )

    print("✅ Weights & Biases initialisé.")

# ==============================================================================
# FONCTION PRINCIPALE
# ==============================================================================

from config import (
    EPOCHS,
    SAVE_BEST_MODEL,
    USE_EARLY_STOPPING,
    PATIENCE,
    MODEL_PATH
)

from utils import (
    save_model,
    compute_metrics,
    print_metrics,
    print_confusion_matrix,
    print_classification_report
)


def main():

    if USE_WANDB:
        init_wandb()

    best_loss = float("inf")
    patience_counter = 0

    print("\nDébut de l'entraînement...\n")

    for epoch in range(EPOCHS):

        print("=" * 70)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print("=" * 70)

        # --------------------------------------------------
        # Entrainement
        # --------------------------------------------------

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE
        )

        # --------------------------------------------------
        # Evaluation
        # --------------------------------------------------

        val_loss, y_true, y_pred = evaluate(
            model,
            test_loader,
            criterion,
            DEVICE
        )

        metrics = compute_metrics(
            y_true,
            y_pred
        )

        # ==========================================================
        # LOG W&B
        # ==========================================================

        if USE_WANDB:

            wandb.log({

                "epoch": epoch + 1,

                "train_loss": train_loss,

                "validation_loss": val_loss,

                "accuracy": metrics["accuracy"],

                "precision": metrics["precision"],

                "recall": metrics["recall"],

                "f1_score": metrics["f1"]

            })

        print(f"\nTrain Loss : {train_loss:.4f}")
        print(f"Valid Loss : {val_loss:.4f}")

        print_metrics(metrics)

        # --------------------------------------------------
        # Sauvegarde du meilleur modèle
        # --------------------------------------------------

        if SAVE_BEST_MODEL and val_loss < best_loss:

            best_loss = val_loss

            save_model(model)

            if USE_WANDB:

                artifact = wandb.Artifact(

                    name="bert-job-classifier",

                    type="model",

                    description="Best BERT model"

                )

                artifact.add_file(MODEL_PATH)

                wandb.log_artifact(artifact)

            patience_counter = 0

            print("Nouveau meilleur modèle sauvegardé.")

        else:

            patience_counter += 1

            print(
                f"Aucune amélioration "
                f"({patience_counter}/{PATIENCE})"
            )

        # --------------------------------------------------
        # Early stopping
        # --------------------------------------------------

        if (
            USE_EARLY_STOPPING
            and patience_counter >= PATIENCE
        ):

            print("\nEarly Stopping déclenché.")

            break

    # ======================================================
    # Evaluation finale
    # ======================================================

    print("\n")
    print("=" * 70)
    print("Evaluation finale")
    print("=" * 70)

    val_loss, y_true, y_pred = evaluate(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    print_metrics(metrics)

    print_classification_report(
        y_true,
        y_pred,
        label_encoder
    )

    print_confusion_matrix(
        y_true,
        y_pred
    )


    if USE_WANDB:

        wandb.log({

            "final_accuracy": metrics["accuracy"],

            "final_precision": metrics["precision"],

            "final_recall": metrics["recall"],

            "final_f1_score": metrics["f1"]

        })

        wandb.log({

            "confusion_matrix":

            wandb.plot.confusion_matrix(

                probs=None,

                y_true=y_true,

                preds=y_pred,

                class_names=label_encoder.classes_.tolist()

            )

        })

    if USE_WANDB:
        wandb.finish()

    print("\nEntraînement terminé.")


# ==============================================================================
# POINT D'ENTREE
# ==============================================================================

if __name__ == "__main__":
    main()