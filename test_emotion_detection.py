import unittest
from unittest.mock import Mock, patch

from EmotionDetection.emotion_detection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    def check_emotion(self, text, expected):
        scores = dict.fromkeys(["anger", "disgust", "fear", "joy", "sadness"], 0.025)
        scores[expected] = 0.9
        response = Mock(status_code=200)
        response.json.return_value = {"emotionPredictions": [{"emotion": scores}]}
        with patch("EmotionDetection.emotion_detection.requests.post",
                   return_value=response):
            self.assertEqual(emotion_detector(text)["dominant_emotion"], expected)

    def test_joy(self):
        self.check_emotion("I am glad this happened", "joy")

    def test_anger(self):
        self.check_emotion("I am really mad about this", "anger")

    def test_disgust(self):
        self.check_emotion("I feel disgusted just hearing about this", "disgust")

    def test_sadness(self):
        self.check_emotion("I am so sad about this", "sadness")

    def test_fear(self):
        self.check_emotion("I am really afraid that this will happen", "fear")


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
