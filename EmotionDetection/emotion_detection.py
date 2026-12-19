"""Emotion detection using the Watson NLP emotion model."""

import requests

WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/v1/"
    "watson.runtime.nlp.v1/NlpService/EmotionPredict"
)


def emotion_detector(text):
    """Return emotion scores and the dominant emotion for *text*.

    A blank input or a failed Watson request returns the required error shape.
    """
    if not isinstance(text, str) or not text.strip():
        return {"anger": None, "disgust": None, "fear": None,
                "joy": None, "sadness": None, "dominant_emotion": None}

    try:
        response = requests.post(
            WATSON_URL,
            json={"raw_document": {"text": text}},
            headers={"grpc-metadata-mm-model-id":
                     "emotion_aggregated-workflow_lang_en_stock"},
            timeout=30,
        )
    except requests.RequestException:
        return {"anger": None, "disgust": None, "fear": None,
                "joy": None, "sadness": None, "dominant_emotion": None}
    if response.status_code == 400:
        return {"anger": None, "disgust": None, "fear": None,
                "joy": None, "sadness": None, "dominant_emotion": None}
    if response.status_code != 200:
        return {"anger": None, "disgust": None, "fear": None,
                "joy": None, "sadness": None, "dominant_emotion": None}

    emotions = response.json()["emotionPredictions"][0]["emotion"]
    dominant_emotion = max(emotions, key=emotions.get)
    return {
        "anger": emotions.get("anger"),
        "disgust": emotions.get("disgust"),
        "fear": emotions.get("fear"),
        "joy": emotions.get("joy"),
        "sadness": emotions.get("sadness"),
        "dominant_emotion": dominant_emotion,
    }
