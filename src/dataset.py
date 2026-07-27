"""
dataset.py

Création du Dataset PyTorch pour BERT.
"""

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

from config import PRETRAINED_MODEL_NAME, MAX_LENGTH


class JobDataset(Dataset):
    """
    Dataset PyTorch pour la classification du niveau d'expérience
    à partir de la description d'une offre d'emploi.
    """

    def __init__(self, texts, labels):
        """
        Parameters
        ----------
        texts : list[str]
            Liste des descriptions.

        labels : list[int]
            Labels encodés.
        """

        self.texts = list(texts)
        self.labels = list(labels)

        self.tokenizer = BertTokenizer.from_pretrained(
            PRETRAINED_MODEL_NAME
        )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        text = str(self.texts[index])

        label = self.labels[index]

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

            "input_ids": encoding["input_ids"].squeeze(0),

            "attention_mask": encoding["attention_mask"].squeeze(0),

            "token_type_ids": encoding["token_type_ids"].squeeze(0),

            "label": torch.tensor(
                label,
                dtype=torch.long
            )

        }