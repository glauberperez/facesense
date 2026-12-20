"""FastAPI app: MJPEG live stream, enrollment and people/events API, static UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import enrollment
from .config import Settings
from .engine import FaceEngine
from .enrollment import EnrollmentError
from .pipeline import Pipeline
from .storage import Store

STATIC = Path(__file__).parent / "static"


def create_app(source: str | int = 0, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(settings.db_path)
        engine = FaceEngine(settings)
        pipeline = Pipeline(engine, store, settings, source)
        pipeline.start()
        state.update(store=store, engine=engine, pipeline=pipeline)
        yield
        pipeline.stop()

    app = FastAPI(title="FaceSense", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def store() -> Store:
        return state["store"]

    def pipeline() -> Pipeline:
        return state["pipeline"]

    async def read_uploads(files: list[UploadFile] | None) -> list[tuple[str, bytes]]:
        return [(f.filename or "foto", await f.read()) for f in (files or []) if f.filename]

    def collect_samples(uploads: list[tuple[str, bytes]]):
        if uploads:
            return enrollment.samples_from_images(state["engine"], uploads)
        return pipeline().capture_samples()

    # ---- UI & stream --------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/stream")
    async def stream():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

        async def frames():
            last = -1
            while True:
                last = await asyncio.to_thread(pipeline().wait_frame, last, 1.0)
                yield boundary + pipeline().jpeg() + b"\r\n"

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/live")
    def live():
        p = pipeline()
        return {"fps": round(p.fps, 1), "camera_ok": p.camera_ok, "faces": p.live_faces()}

    # ---- people -------------------------------------------------------------

    @app.get("/api/people")
    def list_people():
        return [p.public(reveal_cpf=True) for p in store().list_people()]

    @app.post("/api/people", status_code=201)
    async def create_person(
        name: Annotated[str, Form()],
        cpf: Annotated[str, Form()] = "",
        notes: Annotated[str, Form()] = "",
        files: Annotated[list[UploadFile] | None, File()] = None,
    ):
        """Register a person. With photos, uses them; without, captures from the webcam."""
        uploads = await read_uploads(files)

        def work():
            enrollment.validate_fields(store(), name, cpf or None)  # fail fast, before capturing
            samples = collect_samples(uploads)
            return enrollment.enroll(store(), samples, name, cpf or None, notes, settings.match_threshold)

        try:
            person = await asyncio.to_thread(work)
        except EnrollmentError as e:
            raise HTTPException(422, str(e)) from None
        return person.public(reveal_cpf=True)

    @app.post("/api/people/{person_id}/samples")
    async def add_samples(person_id: int, files: Annotated[list[UploadFile] | None, File()] = None):
        if not store().get_person(person_id):
            raise HTTPException(404, "Pessoa não encontrada")
        uploads = await read_uploads(files)

        def work():
            samples = collect_samples(uploads)
            return enrollment.add_samples(store(), person_id, samples, settings.match_threshold)

        try:
            person = await asyncio.to_thread(work)
        except EnrollmentError as e:
            raise HTTPException(422, str(e)) from None
        return person.public(reveal_cpf=True)

    @app.delete("/api/people/{person_id}", status_code=204)
    def delete_person(person_id: int):
        if not store().delete_person(person_id):
            raise HTTPException(404, "Pessoa não encontrada")

    @app.get("/api/people/{person_id}/thumbnail")
    def thumbnail(person_id: int):
        data = store().thumbnail(person_id)
        if not data:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    # ---- events -------------------------------------------------------------

    @app.get("/api/events")
    def events(limit: int = 50):
        return store().recent_events(min(limit, 500))

    return app
