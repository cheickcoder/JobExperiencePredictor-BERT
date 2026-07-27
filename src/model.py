"""
model.py

Définition du modèle BERT pour la classification
du niveau d'expérience des offres d'emploi.
"""

import torch
import torch.nn as nn
from transformers import BertModel

from config import PRETRAINED_MODEL_NAME


class BertJobClassifier(nn.Module):
    """
    Modèle BERT pour la classification de texte.

    Architecture :

        Description
            ↓
        BertModel
            ↓
        Dropout
            ↓
        Linear
            ↓
        Logits
    """

    def __init__(self, num_classes):
        """
        Parameters
        ----------
        num_classes : int
            Nombre de classes à prédire.
        """

        super().__init__()

        # Chargement du modèle BERT pré-entraîné
        self.bert = BertModel.from_pretrained(
            PRETRAINED_MODEL_NAME
        )

        # Taille du vecteur de sortie de BERT
        hidden_size = self.bert.config.hidden_size

        # Dropout pour limiter l'overfitting
        self.dropout = nn.Dropout(p=0.3)

        # Couche de classification
        self.classifier = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None
    ):
        """
        Forward pass.

        Returns
        -------
        logits : Tensor
            Scores de chaque classe.
        """

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )

        # Représentation du token [CLS]
        pooled_output = outputs.pooler_output

        pooled_output = self.dropout(
            pooled_output
        )

        logits = self.classifier(
            pooled_output
        )

        return logits

    def predict(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None
    ):
        """
        Effectue une prédiction.

        Returns
        -------
        predicted_class : Tensor
        probabilities : Tensor
        """

        self.eval()

        with torch.no_grad():

            logits = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predicted_class = torch.argmax(
                probabilities,
                dim=1
            )

        return predicted_class, probabilitiess