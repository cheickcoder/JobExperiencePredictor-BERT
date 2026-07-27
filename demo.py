"""
demo.py

Interface Gradio pour prédire le niveau d'expérience
à partir de la description d'une offre d'emploi.
"""

import gradio as gr

from predict import JobExperiencePredictor


# ============================================================
# Chargement du modèle une seule fois
# ============================================================

print("Chargement du modèle...")

predictor = JobExperiencePredictor()

print("Modèle chargé avec succès.")


# ============================================================
# Fonction appelée par Gradio
# ============================================================

def predict_experience(description):
    """
    Prédit le niveau d'expérience requis.
    """

    if description is None or description.strip() == "":
        return (
            "Veuillez saisir une description.",
            {}
        )

    result = predictor.predict(description)

    return (
        result["prediction"],
        result["probabilities"]
    )


# ============================================================
# Exemples
# ============================================================

examples = [

    [
        "We are looking for a Senior Java Developer with more than 8 years of experience in Spring Boot, Microservices and AWS."
    ],

    [
        "Looking for an intern passionate about machine learning and Python."
    ],

    [
        "Junior Software Engineer. No experience required."
    ],

    [
        "Chief Executive Officer with more than 15 years of leadership experience."
    ],

]


# ============================================================
# Interface
# ============================================================

with gr.Blocks(
    title="Job Experience Predictor"
) as demo:

    gr.Markdown(
        """
# 🤖 Job Experience Predictor (BERT)

Ce modèle prédit le **niveau d'expérience requis**
à partir de la description d'une offre d'emploi.

**Modèle : BERT (PyTorch + Transformers)**
"""
    )

    with gr.Row():

        with gr.Column():

            description = gr.Textbox(
                label="Description de l'offre",
                placeholder="Collez ici une description d'offre d'emploi...",
                lines=10
            )

            predict_button = gr.Button(
                "Prédire",
                variant="primary"
            )

            clear_button = gr.ClearButton(
                components=[description]
            )

        with gr.Column():

            prediction = gr.Textbox(
                label="Niveau d'expérience prédit"
            )

            probabilities = gr.Label(
                label="Probabilités"
            )

    predict_button.click(
        fn=predict_experience,
        inputs=description,
        outputs=[
            prediction,
            probabilities
        ]
    )

    gr.Examples(
        examples=examples,
        inputs=description
    )


# ============================================================
# Lancement
# ============================================================

if __name__ == "__main__":

    demo.launch(
        debug=True,
        share=False
    )