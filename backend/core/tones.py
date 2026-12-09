from enum import StrEnum
from typing import Literal

EmotionColumn = Literal[
    "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"
]


class Tone(StrEnum):
    HAPPY = "Happy"
    SURPRISING = "Surprising"
    ANGRY = "Angry"
    SUSPENSEFUL = "Suspenseful"
    SAD = "Sad"


TONE_TO_COLUMN: dict[Tone, EmotionColumn] = {
    Tone.HAPPY: "joy",
    Tone.SURPRISING: "surprise",
    Tone.ANGRY: "anger",
    Tone.SUSPENSEFUL: "fear",
    Tone.SAD: "sadness",
}
