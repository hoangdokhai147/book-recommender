from backend.core.tones import TONE_TO_COLUMN, Tone


def test_every_tone_enum_member_has_an_emotion_column():
    assert set(TONE_TO_COLUMN) == set(Tone)
    assert all(isinstance(tone, Tone) for tone in TONE_TO_COLUMN)
