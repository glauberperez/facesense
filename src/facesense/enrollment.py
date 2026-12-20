"""Registering people: turning photos / camera samples into stored face embeddings."""

from __future__ import annotations

import cv2
import numpy as np

from .engine import FaceEngine, FaceResult
from .storage import Person, Store

Sample = tuple[np.ndarray, bytes | None]  # (embedding, jpeg thumbnail)


class EnrollmentError(Exception):
    pass


def make_thumbnail(frame: np.ndarray, face: FaceResult) -> bytes:
    crop = face.crop(frame, margin=0.25)
    crop = cv2.resize(crop, (160, int(160 * crop.shape[0] / max(crop.shape[1], 1))))
    return cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def samples_from_images(engine: FaceEngine, images: list[tuple[str, bytes]]) -> list[Sample]:
    """One sample per photo, using the largest face in each."""
    samples = []
    for name, data in images:
        try:
            faces, img = engine.analyze_image_file(data)
        except ValueError:
            raise EnrollmentError(f"{name}: arquivo de imagem inválido") from None
        if not faces:
            raise EnrollmentError(f"{name}: nenhum rosto encontrado")
        face = max(faces, key=lambda f: f.area)
        samples.append((face.embedding, make_thumbnail(img, face)))
    return samples


def mean_embedding(samples: list[Sample]) -> np.ndarray:
    m = np.mean([e for e, _ in samples], axis=0)
    return m / np.linalg.norm(m)


def check_consistent(samples: list[Sample], min_sim: float = 0.3) -> None:
    """All samples should be the same person: compare each one with the mean of the others."""
    if len(samples) < 2:
        return
    embs = np.stack([e for e, _ in samples])
    total = embs.sum(axis=0)
    for e in embs:
        others = total - e
        if float(e @ others) / np.linalg.norm(others) < min_sim:
            raise EnrollmentError("As amostras parecem ser de pessoas diferentes")


def check_not_registered(
    store: Store, samples: list[Sample], threshold: float, allow: int | None = None
) -> None:
    match, _ = store.match(mean_embedding(samples), threshold)
    if match and match.person.id != allow:
        raise EnrollmentError(f"Esse rosto já está cadastrado como {match.person.name}")


def validate_fields(store: Store, name: str, cpf: str | None) -> None:
    try:
        store.validate_person(name, cpf)
    except ValueError as e:
        raise EnrollmentError(str(e)) from None


def enroll(
    store: Store, samples: list[Sample], name: str, cpf: str | None, notes: str, threshold: float
) -> Person:
    check_consistent(samples)
    check_not_registered(store, samples, threshold)
    try:
        person = store.add_person(name, cpf, notes)
    except ValueError as e:
        raise EnrollmentError(str(e)) from None
    store.add_faces(person.id, samples)
    return store.get_person(person.id)


def add_samples(store: Store, person_id: int, samples: list[Sample], threshold: float) -> Person:
    check_consistent(samples)
    check_not_registered(store, samples, threshold, allow=person_id)
    person = store.get_person(person_id)
    if person.samples and store.similarity_to(person_id, mean_embedding(samples)) < 0.3:
        raise EnrollmentError(f"Esse rosto não parece ser de {person.name}")
    store.add_faces(person_id, samples)
    return store.get_person(person_id)
