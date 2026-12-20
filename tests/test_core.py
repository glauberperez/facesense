"""Fast tests that need no models: CPF, storage/matching, tracker, enrollment checks."""

import numpy as np
import pytest

from facesense import cpf
from facesense.engine import FaceResult
from facesense.enrollment import EnrollmentError, add_samples, enroll
from facesense.storage import Store
from facesense.tracker import Tracker


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def random_embedding(seed):
    return unit(np.random.default_rng(seed).normal(size=512))


def noisy(emb, seed, scale=0.02):
    # Offset the seed so noise never equals another test's random_embedding(seed).
    return unit(emb + np.random.default_rng(10_000 + seed).normal(scale=scale, size=512))


def face(x, emb=None, emotion=5, gender="M", age=30):
    emotions = np.zeros(8, dtype=np.float32)
    emotions[emotion] = 1.0
    return FaceResult(
        bbox=np.array([x, 100, x + 100, 220], dtype=np.float32),
        det_score=0.9,
        embedding=emb if emb is not None else random_embedding(x),
        age=age,
        gender=gender,
        emotions=emotions,
    )


# ---- CPF ------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["529.982.247-25", "52998224725", "111.444.777-35"])
def test_cpf_valid(value):
    assert cpf.is_valid(value)


@pytest.mark.parametrize("value", ["529.982.247-24", "111.111.111-11", "123", ""])
def test_cpf_invalid(value):
    assert not cpf.is_valid(value)


def test_cpf_mask_and_format():
    assert cpf.mask("52998224725") == "***.982.247-**"
    assert cpf.format_cpf("52998224725") == "529.982.247-25"
    assert cpf.mask(None) is None


# ---- storage ----------------------------------------------------------------------


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test.db")


def test_add_and_match(store):
    me = random_embedding(1)
    person = store.add_person("Glauber", "529.982.247-25")
    store.add_faces(person.id, [(noisy(me, i), None) for i in range(3)])

    match, sim = store.match(noisy(me, 99), threshold=0.45)
    assert match is not None and match.person.name == "Glauber" and sim > 0.7

    stranger, sim = store.match(random_embedding(2), threshold=0.45)
    assert stranger is None and sim < 0.3


def test_cpf_rules(store):
    store.add_person("A", "52998224725")
    with pytest.raises(ValueError, match="CPF"):
        store.add_person("B", "529.982.247-25")  # duplicate
    with pytest.raises(ValueError, match="inválido"):
        store.add_person("C", "12345678900")
    assert store.add_person("D").cpf is None  # CPF optional


def test_delete_cascades(store):
    p = store.add_person("Temp")
    store.add_faces(p.id, [(random_embedding(3), b"jpg")])
    store.log_event(p.id, "Feliz", 30, "M", 0.8)
    assert store.delete_person(p.id)
    assert store.match(random_embedding(3), 0.45)[0] is None
    assert store.recent_events() == []
    assert store.thumbnail(p.id) is None


# ---- enrollment -----------------------------------------------------------------


def test_enroll_rejects_duplicate_face(store):
    me = random_embedding(10)
    enroll(store, [(noisy(me, i), None) for i in range(3)], "Glauber", None, "", 0.45)
    with pytest.raises(EnrollmentError, match="já está cadastrado como Glauber"):
        enroll(store, [(noisy(me, i + 10), None) for i in range(3)], "Outro", None, "", 0.45)


def test_enroll_rejects_mixed_people(store):
    samples = [(random_embedding(20), None), (random_embedding(21), None)]
    with pytest.raises(EnrollmentError, match="pessoas diferentes"):
        enroll(store, samples, "Misto", None, "", 0.45)


def test_add_samples_requires_same_person(store):
    me = random_embedding(30)
    p = enroll(store, [(noisy(me, 0), None)], "Glauber", None, "", 0.45)
    assert add_samples(store, p.id, [(noisy(me, 1), None)], 0.45).samples == 2
    with pytest.raises(EnrollmentError, match="não parece ser"):
        add_samples(store, p.id, [(random_embedding(31), None)], 0.45)


# ---- tracker --------------------------------------------------------------------


def test_tracker_keeps_ids_and_smooths():
    tracker = Tracker(alpha=0.5)
    pairs = tracker.update([face(0), face(400)])
    for t, f in pairs:
        t.observe(f)
    (t1, _), (t2, _) = pairs
    # Small movement keeps identities; emotion flips to happiness on track 1.
    pairs = tracker.update([face(10, emotion=4), face(405)])
    assert {t.id for t, _ in pairs} == {t1.id, t2.id}
    for t, f in pairs:
        t.observe(f)
    assert t1.emotions[4] == pytest.approx(0.5) and t1.emotions[5] == pytest.approx(0.5)


def test_observe_ignores_missing_fields():
    tracker = Tracker()
    ((t, f),) = tracker.update([face(0, age=40)])
    t.observe(f)
    bare = FaceResult(bbox=f.bbox, det_score=0.9)  # detection-only frame
    ((t, _),) = tracker.update([bare])
    t.observe(bare)
    assert t.age == 40 and t.gender == "M" and t.emotions is not None


def test_due_spreads_work():
    tracker = Tracker()
    ((t, _),) = tracker.update([face(0)])
    hits = []
    for _ in range(10):
        ((t, _),) = tracker.update([face(0)])
        hits.append(t.due(5))
    assert sum(hits) == 2


def test_tracker_drops_lost_tracks():
    tracker = Tracker(max_misses=2)
    tracker.update([face(0)])
    for _ in range(3):
        tracker.update([])
    assert tracker.tracks == []


def test_identity_majority_vote():
    tracker = Tracker()
    ((t, _),) = tracker.update([face(0)])
    for _ in range(4):
        t.votes.append((7, 0.6))
    t.votes.append((None, 0.2))  # one bad frame doesn't flip identity
    assert t.identity() == (7, pytest.approx(0.6))
    for _ in range(6):
        t.votes.append((None, 0.2))
    assert t.identity()[0] is None
