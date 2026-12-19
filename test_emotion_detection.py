from unittest.mock import Mock, patch

from EmotionDetection.emotion_detection import emotion_detector


def watson_response():
    response = Mock(status_code=200)
    response.json.return_value = {"emotionPredictions": [{"emotion": {
        "anger": 0.01, "disgust": 0.02, "fear": 0.03,
        "joy": 0.90, "sadness": 0.04}}]}
    return response


@patch("EmotionDetection.emotion_detection.requests.post")
def test_returns_scores_and_dominant_emotion(mock_post):
    mock_post.return_value = watson_response()
    result = emotion_detector("I am happy")
    assert result["joy"] == 0.90
    assert result["dominant_emotion"] == "joy"


def test_blank_input_returns_error_shape():
    result = emotion_detector("")
    assert result["dominant_emotion"] is None


@patch("EmotionDetection.emotion_detection.requests.post")
def test_non_200_returns_error_shape(mock_post):
    mock_post.return_value = Mock(status_code=400)
    assert emotion_detector("bad request")["dominant_emotion"] is None
