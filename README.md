# 🚀 JobExperiencePredictor-BERT

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)
![Gradio](https://img.shields.io/badge/Gradio-Web%20Demo-orange.svg)
![Weights & Biases](https://img.shields.io/badge/W&B-Experiment%20Tracking-yellowgreen.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

# 📌 Présentation

**JobExperiencePredictor-BERT** est une application de Deep Learning permettant de prédire automatiquement le **niveau d'expérience requis** d'une offre d'emploi à partir de sa description.

Le projet repose sur un modèle **BERT (Bidirectional Encoder Representations from Transformers)** pré-entraîné de Hugging Face, affiné (Fine-Tuning) avec **PyTorch**.

Une interface web a été développée avec **Gradio** afin de permettre aux utilisateurs de tester facilement le modèle.

Les expériences d'entraînement sont suivies avec **Weights & Biases (W&B)**.

---

# 🎯 Objectifs

Le projet permet de :

- Nettoyer automatiquement le dataset
- Prétraiter les descriptions des offres
- Entraîner un modèle BERT
- Prédire automatiquement le niveau d'expérience
- Évaluer les performances du modèle
- Visualiser les métriques avec W&B
- Tester le modèle via une interface Gradio

---

# 📂 Jeu de données

Dataset utilisé :

```
fake_job_postings 2.csv
```

Colonnes utilisées :

| Colonne | Description |
|----------|-------------|
| description | Description de l'offre |
| required_experience | Niveau d'expérience demandé |

Toutes les autres colonnes sont ignorées.

---

# 🏷️ Classes prédites

Le modèle prédit une des classes suivantes :

- Internship
- Entry level
- Associate
- Mid-Senior level
- Director
- Executive
- Not Applicable

---

# 🧹 Prétraitement des données

Les étapes de préparation sont :

- Chargement du CSV avec Pandas
- Suppression des valeurs manquantes
- Suppression des descriptions vides
- Encodage des classes avec LabelEncoder
- Découpage Train / Test
- Tokenisation avec BERT Tokenizer
- Padding
- Attention Mask
- Conversion en Dataset PyTorch

---

# 🧠 Architecture du modèle

```
Description

        │
        ▼

BERT Tokenizer

        │
        ▼

Input IDs
Attention Mask
Token Type IDs

        │
        ▼

BERT-base-uncased

        │
        ▼

Pooler Output ([CLS])

        │
        ▼

Dropout

        │
        ▼

Linear Layer

        │
        ▼

Softmax

        │
        ▼

Classe prédite
```

---

# 🛠️ Technologies utilisées

- Python 3.10+
- PyTorch
- Hugging Face Transformers
- Scikit-Learn
- Pandas
- NumPy
- Gradio
- tqdm
- Joblib
- Weights & Biases (W&B)

---

# 📁 Structure du projet

```
JobExperiencePredictor-BERT
│
├── data/
│   └── fake_job_postings 2.csv
│
├── models/
│   ├── bert_classifier.pth
│   ├── label_encoder.pkl
│   └── tokenizer/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── demo.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## 1. Cloner le dépôt

```bash
git clone https://github.com/cheickcoder/JobExperiencePredictor-BERT.git

cd JobExperiencePredictor-BERT
```

---

## 2. Créer un environnement virtuel

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

# 📊 Suivi des expériences avec Weights & Biases

Créer un compte :

https://wandb.ai/

Installer :

```bash
pip install wandb
```

Connexion :

```bash
wandb login
```

Le navigateur s'ouvrira automatiquement.

Pendant l'entraînement, W&B enregistrera automatiquement :

- Train Loss
- Validation Loss
- Accuracy
- Precision
- Recall
- F1-score
- Hyperparamètres
- Courbes d'entraînement
- Historique des expériences

---

# 🚀 Entraîner le modèle

```bash
python train.py
```

À la fin de l'entraînement :

```
models/
│
├── bert_classifier.pth
├── label_encoder.pkl
```

---

# 🔍 Faire une prédiction

```bash
python predict.py
```

Exemple :

```
Description :

We are looking for a Senior Java Developer with more than 8 years of experience.

Résultat :

Prediction :
Mid-Senior level

Confidence :
98.24 %
```

---

# 🌐 Interface Gradio

Lancer :

```bash
python demo.py
```

Ouvrir ensuite :

```
http://127.0.0.1:7860
```

Fonctionnalités :

- saisie libre
- prédiction instantanée
- affichage des probabilités
- exemples intégrés

---

# 📈 Métriques évaluées

Le projet calcule automatiquement :

- Accuracy
- Precision
- Recall
- F1-score
- Classification Report
- Confusion Matrix

---

# ⚙️ Hyperparamètres

| Paramètre | Valeur |
|------------|--------|
| Modèle | bert-base-uncased |
| Batch Size | 16 |
| Epochs | 3 |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss |
| Max Length | 256 |

---

# 📊 Résultats

À chaque époque, le projet affiche :

```
Epoch 1/3

Train Loss

Validation Loss

Accuracy

Precision

Recall

F1-score
```

Le meilleur modèle est automatiquement sauvegardé.

---

# 📉 Visualisation avec W&B

Les graphiques suivants sont disponibles :

- Loss
- Accuracy
- Precision
- Recall
- F1-score
- Learning Rate
- Confusion Matrix
- Historique des expériences

---

# ⚠️ Difficultés rencontrées

Les principales difficultés rencontrées sont :

- temps d'entraînement élevé
- ma machine pas trop adapté à faire les entrainements
- faire plus que ce qui m'a été demandé

---

# 🎁 Bonus

Le projet propose :

- Interface Gradio
- Suivi des expériences avec W&B
- Sauvegarde automatique du meilleur modèle
- Gestion du GPU
- Early Stopping
- Calcul des métriques
- Matrice de confusion

---

# 👨‍💻 Auteur

**Nom :** Tidjane Cheick Keita

Projet réalisé dans le cadre du devoir :

**Classification de texte avec BERT (PyTorch + Hugging Face + Gradio + Weights & Biases)**

---

# 📄 Licence

Ce projet est distribué sous la licence MIT.