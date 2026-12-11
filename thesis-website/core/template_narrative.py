"""Template-based narrative generation — always works, no API needed."""

DISEASE_INFO = {
    "akiec": {
        "name": "Actinic Keratoses",
        "description": "a pre-cancerous scaly skin lesion caused by UV exposure",
        "recommendation": "schedule a dermatology appointment for evaluation and possible biopsy",
        "severity": "moderate",
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "description": "the most common type of skin cancer, typically slow-growing",
        "recommendation": "seek medical evaluation promptly — treatment is highly effective when caught early",
        "severity": "moderate",
    },
    "bkl": {
        "name": "Benign Keratosis",
        "description": "a non-cancerous skin growth that is generally harmless",
        "recommendation": "routine monitoring is recommended; consult a dermatologist if it changes",
        "severity": "low",
    },
    "df": {
        "name": "Dermatofibroma",
        "description": "a benign firm skin nodule, commonly found on the legs",
        "recommendation": "no urgent action needed; mention it during your next routine skin check",
        "severity": "low",
    },
    "mel": {
        "name": "Melanoma",
        "description": "the most serious form of skin cancer, requiring immediate attention",
        "recommendation": "seek immediate consultation with a dermatologist — early detection is critical",
        "severity": "high",
    },
    "nv": {
        "name": "Melanocytic Nevi (Mole)",
        "description": "a common mole formed by clusters of melanocytes",
        "recommendation": "monitor for changes in size, shape, or color; follow the ABCDE rule",
        "severity": "low",
    },
    "vasc": {
        "name": "Vascular Lesion",
        "description": "a lesion involving blood vessels, usually benign",
        "recommendation": "consult a dermatologist if it grows, bleeds, or causes discomfort",
        "severity": "low",
    },
}


def generate_template_narrative(prediction_results: dict) -> str:
    """Generate a patient-friendly narrative from prediction results."""
    cls = prediction_results["predicted_class"]
    confidence = prediction_results["confidence"]
    info = DISEASE_INFO.get(cls, {})
    name = info.get("name", cls)
    description = info.get("description", "a skin condition")
    recommendation = info.get("recommendation", "consult a qualified dermatologist")
    gradcam_region = prediction_results.get("gradcam_region", "the lesion area")
    top_3 = prediction_results.get("top_3", [])

    pct = confidence * 100

    if confidence >= 0.80:
        opening = (
            f"This skin lesion is most likely **{name}** — {description} "
            f"(confidence: {pct:.1f}%)."
        )
    elif confidence >= 0.60:
        opening = (
            f"This lesion appears to be **{name}** ({description}), "
            f"though some uncertainty remains (confidence: {pct:.1f}%)."
        )
    else:
        alt_name = ""
        if len(top_3) > 1:
            alt_cls = top_3[1][0]
            alt_name = DISEASE_INFO.get(alt_cls, {}).get("name", alt_cls)
            alt_note = f" An alternative possibility is {alt_name}."
        else:
            alt_note = ""
        opening = (
            f"The analysis is inconclusive. The most likely classification is "
            f"**{name}** (confidence: {pct:.1f}%).{alt_note}"
        )

    gradcam_note = f"The AI focused its analysis on {gradcam_region} of the image."
    action = f"Recommendation: {recommendation}."
    disclaimer = "This is an AI-assisted analysis only — not a medical diagnosis."

    return f"{opening}\n\n{gradcam_note}\n\n{action} {disclaimer}"
