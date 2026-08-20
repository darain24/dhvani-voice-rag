import pytest

from app.pipeline import _normalize_transcription_language


@pytest.mark.parametrize(
    ("provider_language", "transcript", "expected"),
    [
        ("English", "What is photosynthesis?", "en"),
        ("Hindi", "प्रकाश संश्लेषण क्या है?", "hi"),
        ("Tamil", "ஒளிச்சேர்க்கை என்றால் என்ன?", "ta"),
        ("Telugu", "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి?", "te"),
        ("Bengali", "সালোকসংশ্লেষণ কী?", "bn"),
        ("Gujarati", "પ્રકાશસંશ્લેષણ શું છે?", "gu"),
        ("Marathi", "प्रकाशसंश्लेषण म्हणजे काय?", "mr"),
        ("Kannada", "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು?", "kn"),
        ("Malayalam", "പ്രകാശസംശ്ലേഷണം എന്താണ്?", "ml"),
        ("Punjabi", "ਪ੍ਰਕਾਸ਼ ਸੰਸ਼ਲੇਸ਼ਣ ਕੀ ਹੈ?", "pa"),
        ("hi-IN", "प्रकाश संश्लेषण क्या है?", "hi"),
    ],
)
def test_normalize_transcription_language(provider_language, transcript, expected):
    assert _normalize_transcription_language(provider_language, transcript) == expected
