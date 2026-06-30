from src.classify import CRITICAL, MINOR, OK, classify_severity, is_pass
from src.detect import Detection


def _det(label, conf=0.9):
    return Detection(label=label, confidence=conf, bbox=(0, 0, 10, 10), area=100)


def test_no_defects_is_ok():
    assert classify_severity([]) == OK


def test_single_dark_region_is_minor():
    assert classify_severity([_det("dark_region")]) == MINOR


def test_any_crack_is_critical():
    assert classify_severity([_det("crack")]) == CRITICAL


def test_many_defects_is_critical():
    dets = [_det("dark_region"), _det("micro_crack"), _det("dark_region")]
    assert classify_severity(dets, critical_count=3) == CRITICAL


def test_low_confidence_ignored():
    assert classify_severity([_det("crack", conf=0.1)]) == OK


def test_is_pass():
    assert is_pass(OK)
    assert is_pass(MINOR)
    assert not is_pass(CRITICAL)
