"""
predict.py

Prédiction du niveau d'expérience d'une offre d'emploi
à partir de sa description.
"""

import torch
from transformers import BertTokenizer

from config import (
    PRETRAINED_MODEL_NAME,
    MAX_LENGTH,
    DEVICE
)

from model import BertJobClassifier
from utils import load_model, load_label_encoder


class JobExperiencePredictor:
    """
    Classe permettant de charger le modèle
    puis de réaliser des prédictions.
    """

    def __init__(self):

        # Chargement du LabelEncoder
        self.label_encoder = load_label_encoder()

        # Nombre de classes
        self.num_classes = len(self.label_encoder.classes_)

        # Chargement du tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(
            PRETRAINED_MODEL_NAME
        )

        # Chargement du modèle
        self.model = BertJobClassifier(
            num_classes=self.num_classes
        )

        self.model = load_model(self.model)

    def preprocess(self, text):
        """
        Tokenise le texte.
        """

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].to(DEVICE),
            "attention_mask": encoding["attention_mask"].to(DEVICE),
            "token_type_ids": encoding["token_type_ids"].to(DEVICE)
        }

    def predict(self, text):
        """
        Effectue une prédiction.

        Returns
        -------
        dict
        """

        self.model.eval()

        inputs = self.preprocess(text)

        with torch.no_grad():

            logits = self.model(

                input_ids=inputs["input_ids"],

                attention_mask=inputs["attention_mask"],

                token_type_ids=inputs["token_type_ids"]

            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        predicted_label = self.label_encoder.inverse_transform(
            prediction.cpu().numpy()
        )[0]

        return {

            "prediction": predicted_label,

            "confidence": float(confidence.item()),

            "probabilities": {

                label: float(prob)

                for label, prob in zip(

                    self.label_encoder.classes_,

                    probabilities.squeeze().cpu().numpy()

                )

            }

        }


# ==============================================================================
# TEST
# ==============================================================================

if __name__ == "__main__":

    predictor = JobExperiencePredictor()

    while True:

        print("\n" + "=" * 60)

        text = input("Description (q pour quitter) : ")

        if text.lower() == "q":
            break

        result = predictor.predict(text)

        print("\nClasse prédite :")
        print(result["prediction"])

        print(
            f"Confiance : "
            f"{result['confidence']*100:.2f}%"
        )

        print("\nProbabilités :")

        for label, probability in result["probabilities"].items():

            print(
                f"{label:<20}"
                f"{probability*100:.2f}%"
            )