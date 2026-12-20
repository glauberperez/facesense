"""Command line: `facesense serve | enroll | people | delete`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings


def _source(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app

    print(f"FaceSense em http://{args.host}:{args.port}")
    uvicorn.run(create_app(_source(args.source)), host=args.host, port=args.port, log_level="warning")


def cmd_enroll(args: argparse.Namespace) -> None:
    from . import enrollment
    from .engine import FaceEngine
    from .storage import Store

    settings = Settings()
    store, engine = Store(settings.db_path), FaceEngine(settings)
    images = [(p.name, p.read_bytes()) for p in map(Path, args.images)]
    try:
        enrollment.validate_fields(store, args.name, args.cpf)
        samples = enrollment.samples_from_images(engine, images)
        person = enrollment.enroll(store, samples, args.name, args.cpf, args.notes, settings.match_threshold)
    except enrollment.EnrollmentError as e:
        sys.exit(f"Erro: {e}")
    print(f"Cadastrado #{person.id} {person.name} ({person.samples} amostras)")


def cmd_people(args: argparse.Namespace) -> None:
    from .storage import Store

    people = Store(Settings().db_path).list_people()
    if not people:
        print("Nenhuma pessoa cadastrada.")
    for p in people:
        info = p.public()
        print(f"#{p.id:<4} {p.name:<30} {info['cpf_masked'] or '-':<16} {p.samples} amostras")


def cmd_delete(args: argparse.Namespace) -> None:
    from .storage import Store

    if Store(Settings().db_path).delete_person(args.id):
        print(f"Pessoa #{args.id} e todos os seus dados foram apagados.")
    else:
        sys.exit(f"Pessoa #{args.id} não encontrada")


def main() -> None:
    parser = argparse.ArgumentParser(prog="facesense", description="Reconhecimento facial local")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("serve", help="inicia a interface web com a webcam")
    p.add_argument("--source", default="0", help="índice da webcam, ou caminho de vídeo/imagem")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("enroll", help="cadastra uma pessoa a partir de fotos")
    p.add_argument("images", nargs="+")
    p.add_argument("--name", required=True)
    p.add_argument("--cpf")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("people", help="lista pessoas cadastradas")
    p.set_defaults(func=cmd_people)

    p = sub.add_parser("delete", help="apaga uma pessoa e seus dados")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    args.func(args)
