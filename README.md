# FaceSense

Reconhecimento facial **100% local** pela webcam: detecta rostos, identifica pessoas cadastradas
(nome + CPF), estima emoção, idade e gênero, e registra um histórico de quem passou pela câmera.
Nenhuma imagem ou dado biométrico sai da sua máquina.

<!-- TODO: GIF de demonstração (grave você mesmo pela webcam) -->

## Funcionalidades

- **Identidade**: cadastro de pessoas (nome, CPF validado, observações) pela webcam ou por fotos;
  reconhecimento em tempo real com embeddings ArcFace e votação ao longo dos frames
- **Emoção**: 8 classes (feliz, neutro, triste, surpresa, raiva, medo, nojo, desprezo), suavizada no tempo
- **Atributos**: idade e gênero estimados
- **Histórico**: log de eventos ("Fulano apareceu, feliz, 14:02") com intervalo mínimo por pessoa
- **Proteções no cadastro**: recusa um rosto que já está cadastrado, amostras de pessoas diferentes
  e mais de um rosto na câmera; CPF mascarado no vídeo (`***.456.789-**`)
- **Interface web** simples + **CLI**

## Arquitetura

```
webcam ──► thread de captura (sempre o frame mais recente, sem lag acumulado)
             │
             ▼
        detecção SCRFD ─────────────────────► todo frame (~11 ms)
             │
             ▼
        tracker por IoU (ID estável por rosto)
             │
             ├─► ArcFace + idade/gênero ─────► rostos novos e depois 1 a cada 5 frames
             │      └─► busca por cosseno no banco ─► votação da identidade
             └─► emoção HSEmotion ───────────► no máximo 2 rostos por frame (os mais desatualizados)
             │
             ▼
        anotação + MJPEG ──► navegador        eventos ──► SQLite
```

Executar os modelos pesados só quando o tracker precisa mantém o sistema em tempo real mesmo com vários rostos.

| Etapa | Modelo | Tempo (M2 Pro, CoreML) |
|---|---|---|
| Detecção | SCRFD 10G (`buffalo_l`) | ~11 ms / frame |
| Identidade | ArcFace R50 (WebFace600K) | ~3–5 ms / rosto |
| Idade/gênero | InsightFace genderage | ~1 ms / rosto |
| Emoção | HSEmotion EfficientNet-B0 (AffectNet) | ~17 ms / rosto |

Medido: ~22 FPS com 2 rostos e ~18 FPS com 6 rostos, com a CPU ocupada por outros processos.

## Como rodar

Requer Python 3.11+ e [uv](https://docs.astral.sh/uv/). Testado em macOS (Apple Silicon). Em Linux/Windows
funciona via CPU ou CUDA (a câmera usa AVFoundation no macOS; ajuste `source.py` em outros sistemas).

```bash
uv sync
uv run facesense serve          # abre em http://127.0.0.1:8000
```

Na primeira execução os modelos (~300 MB) são baixados para `~/.insightface` e `~/.facesense`.
No macOS, permita o acesso à câmera para o seu terminal (Ajustes > Privacidade e Segurança > Câmera).

### CLI

```bash
uv run facesense serve --source 1             # outra câmera
uv run facesense serve --source video.mp4     # arquivo de vídeo
uv run facesense enroll foto1.jpg foto2.jpg --name "Maria" --cpf 529.982.247-25
uv run facesense people                       # lista cadastrados
uv run facesense delete 3                     # apaga a pessoa e todos os seus dados
```

### Configuração (variáveis de ambiente)

| Variável | Padrão | Descrição |
|---|---|---|
| `FACESENSE_DATA_DIR` | `data` | onde fica o banco SQLite |
| `FACESENSE_MATCH_THRESHOLD` | `0.45` | similaridade mínima para reconhecer alguém |
| `FACESENSE_MODEL_PACK` | `buffalo_l` | `buffalo_s` para máquinas mais fracas |
| `FACESENSE_DET_SIZE` | `640` | resolução de entrada do detector |

## API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/stream` | vídeo anotado (MJPEG) |
| GET | `/api/live` | rostos no frame atual (identidade, emoção, idade, gênero) |
| GET | `/api/people` | pessoas cadastradas |
| POST | `/api/people` | cadastra (form: `name`, `cpf`, `notes`, `files[]` opcional; sem fotos usa a webcam) |
| POST | `/api/people/{id}/samples` | adiciona amostras (webcam ou fotos) |
| DELETE | `/api/people/{id}` | apaga a pessoa, embeddings, fotos e eventos |
| GET | `/api/events` | histórico recente |

Documentação interativa em `/docs`.

## Desenvolvimento

```bash
uv run pytest        # testes (não precisam dos modelos)
uv run ruff check src tests
```

## Privacidade e LGPD

Rosto e CPF são **dados pessoais sensíveis** (biometria) pela LGPD. Este projeto foi feito para uso pessoal/educacional:

- tudo roda localmente; o servidor escuta só em `127.0.0.1` por padrão
- o banco (`data/`) está no `.gitignore`: **nunca o publique**
- cadastre apenas pessoas que consentiram; `facesense delete` / o botão "excluir" removem todos os dados da pessoa
- estimativas de emoção, idade e gênero são aproximações estatísticas e podem errar, principalmente com
  iluminação ruim; não use para decisões sobre pessoas

## Licenças

- Código: MIT
- Modelos **InsightFace** (`buffalo_l`): uso **apenas não comercial/pesquisa**
  ([detalhes](https://github.com/deepinsight/insightface#license)). Os pesos não são distribuídos neste
  repositório; são baixados na primeira execução.
- Modelo **HSEmotion**: Apache-2.0 ([repo](https://github.com/HSE-asavchenko/face-emotion-recognition))
