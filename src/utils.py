"""
utils.py

Fonctions utilitaires du projet.
"""

import random
import joblib
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from config import (
    MODEL_PATH,
    LABEL_ENCODER_PATH,
    DEVICE,
    SEED
)


# ==============================================================================
# REPRODUCTIBILITE
# ==============================================================================

def set_seed(seed=SEED):
    """
    Fixe les graines aléatoires pour rendre les résultats reproductibles.
    """

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================================
# SAUVEGARDE MODELE
# ==============================================================================

def save_model(model):
    """
    Sauvegarde les poids du modèle.
    """

    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

    print(f"\n✅ Modèle sauvegardé : {MODEL_PATH}")


def load_model(model):
    """
    Charge les poids du modèle.
    """

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# ==============================================================================
# LABEL ENCODER
# ==============================================================================

def save_label_encoder(label_encoder):
    """
    Sauvegarde le LabelEncoder.
    """

    joblib.dump(
        label_encoder,
        LABEL_ENCODER_PATH
    )

    print(f"✅ LabelEncoder sauvegardé : {LABEL_ENCODER_PATH}")


def load_label_encoder():
    """
    Charge le LabelEncoder.
    """

    return joblib.load(
        LABEL_ENCODER_PATH
    )


# ==============================================================================
# METRIQUES
# ==============================================================================

def compute_metrics(y_true, y_pred):
    """
    Calcule Accuracy, Precision, Recall et F1-score.
    """

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ==============================================================================
# AFFICHAGE DES METRIQUES
# ==============================================================================

def print_metrics(metrics):
    """
    Affiche les métriques de manière lisible.
    """

    print("\n==============================")
    print("Evaluation")
    print("==============================")

    print(f"Accuracy :  {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall :    {metrics['recall']:.4f}")
    print(f"F1-score :  {metrics['f1']:.4f}")

    print("==============================\n")


# ==============================================================================
# MATRICE DE CONFUSION
# ==============================================================================

def print_confusion_matrix(y_true, y_pred):
    """
    Affiche la matrice de confusion.
    """

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    print("\nMatrice de confusion\n")
    print(cm)


# ==============================================================================
# RAPPORT DE CLASSIFICATION
# ==============================================================================

def print_classification_report(
    y_true,
    y_pred,
    label_encoder
):
    """
    Affiche le rapport complet.
    """

    target_names = label_encoder.classes_

    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0
    )

    print("\nClassification Report\n")
    print(report)


# ==============================================================================
# PREDICTION
# ==============================================================================

def predict_from_logits(logits):
    """
    Convertit les logits en probabilités et classe prédite.
    """

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    predictions = torch.argmax(
        probabilities,
        dim=1
    )

    return predictions, probabilities


# ==============================================================================
# COMPTE LES PARAMETRES
# ==============================================================================

def count_parameters(model):
    """
    Retourne le nombre de paramètres entraînables.
    """

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ==============================================================================
# INFORMATIONS MODELE
# ==============================================================================

def print_model_info(model):
    """
    Affiche des informations sur le modèle.
    """

    print("\n==============================")
    print("Informations du modèle")
    print("==============================")

    print(f"Device : {DEVICE}")

    print(
        f"Paramètres entraînables : "
        f"{count_parameters(model):,}"
    )

    print("==============================\n")