"""Download dos pesos do GPT-2 publicados pela OpenAI (seção 5.5).

O livro baixa o checkpoint do TensorFlow (model.ckpt.*) com o gpt_download.py
do repositório dele. O projeto baixa os mesmos pesos da conta da OpenAI no
Hugging Face (openai-community), em safetensors: mesmos números, outro
formato de arquivo, e nenhuma dependência nova (ver safetensors.py). Os testes
de tests/test_book_checkpoints_ch6.py conferem que são os mesmos pesos: os
valores da tabela de tokens impressos na p. 162-163 e o texto gerado na p. 167
saem idênticos.

Reprodutibilidade e integridade, as mesmas preocupações do src/corpus.py:

- Cada tamanho aponta para um COMMIT do repositório, e não para `main`: se o
  arquivo for trocado lá, a URL continua devolvendo o mesmo.
- O tamanho e o SHA-256 de cada arquivo estão fixados aqui. Download truncado
  ou arquivo trocado falha na hora, e não como texto sem sentido no meio de um
  experimento.
- O download vai para um arquivo .part e só é renomeado depois de conferido.

Os arquivos ficam em checkpoints/gpt2/<tamanho>/model.safetensors, fora do
controle de versão (.gitignore), como os checkpoints da Sprint 5.
"""

import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from src.corpus import PROJECT_ROOT

GPT2_DIR = PROJECT_ROOT / "checkpoints" / "gpt2"
WEIGHTS_FILENAME = "model.safetensors"

# Leitura em blocos de 1 MB: o hash é calculado durante o download, sem
# reler o arquivo de 0,5 a 6 GB depois.
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class GPT2Release:
    """Onde estão os pesos de um tamanho do GPT-2 e como conferir o arquivo."""

    repository: str
    revision: str
    size_bytes: int
    sha256: str

    @property
    def url(self) -> str:
        return (
            f"https://huggingface.co/{self.repository}/resolve/"
            f"{self.revision}/{WEIGHTS_FILENAME}"
        )


# Os nomes são os de GPT2_CONFIGS (src/model/config.py); o número entre
# parênteses no livro ("gpt2-small (124M)") é o que a OpenAI usa nas pastas.
GPT2_RELEASES = {
    "gpt2-small": GPT2Release(
        "openai-community/gpt2",
        "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        548_105_171,
        "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    ),
    "gpt2-medium": GPT2Release(
        "openai-community/gpt2-medium",
        "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
        1_519_984_962,
        "fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd",
    ),
    "gpt2-large": GPT2Release(
        "openai-community/gpt2-large",
        "32b71b12589c2f8d625668d2335a01cac3249519",
        3_247_159_078,
        "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce",
    ),
    "gpt2-xl": GPT2Release(
        "openai-community/gpt2-xl",
        "15ea56dee5df4983c59b2538573817e1667135e2",
        6_431_829_964,
        "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a",
    ),
}

# A pasta de cada tamanho leva o nome da OpenAI, como o models_dir do livro.
OPENAI_SIZE_NAMES = {
    "gpt2-small": "124M",
    "gpt2-medium": "355M",
    "gpt2-large": "774M",
    "gpt2-xl": "1558M",
}


def gpt2_weights_path(model_name: str) -> Path:
    """Onde o arquivo de pesos de `model_name` fica (exista ou não)."""
    _release(model_name)
    return GPT2_DIR / OPENAI_SIZE_NAMES[model_name] / WEIGHTS_FILENAME


def download_gpt2(model_name: str = "gpt2-small", force_download: bool = False) -> Path:
    """Devolve o caminho dos pesos de `model_name`, baixando na primeira vez.

    Args:
        model_name: "gpt2-small" (523 MB), "gpt2-medium" (1,4 GB),
            "gpt2-large" (3,0 GB) ou "gpt2-xl" (6,0 GB). MB = 2^20 bytes, como nos relatórios.
        force_download: baixa de novo mesmo com o arquivo presente.

    Returns:
        O caminho do model.safetensors conferido.

    Raises:
        ValueError: nome desconhecido, ou arquivo baixado com tamanho ou
            SHA-256 diferente do fixado (o arquivo ruim é apagado).

    Um arquivo já presente é conferido só pelo tamanho: refazer o SHA-256 de
    gigabytes a cada carga custaria segundos sem proteger de nada que o
    tamanho não pegue. O SHA-256 completo é feito uma vez, no download.
    """
    release = _release(model_name)
    path = gpt2_weights_path(model_name)

    if path.exists() and not force_download:
        if path.stat().st_size != release.size_bytes:
            raise ValueError(
                f"{path} tem {path.stat().st_size} bytes, esperado "
                f"{release.size_bytes}. Rode com force_download=True."
            )
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    received = 0

    print(
        f"Baixando {model_name} ({release.size_bytes / 2**20:.0f} MB) de {release.url}",
        file=sys.stderr,
    )
    with urllib.request.urlopen(release.url, timeout=60) as response, open(partial, "wb") as out:
        next_report = 0
        while chunk := response.read(CHUNK_BYTES):
            out.write(chunk)
            digest.update(chunk)
            received += len(chunk)
            if received >= next_report:
                print(
                    f"  {received / 2**20:7.0f} / {release.size_bytes / 2**20:.0f} MB",
                    file=sys.stderr,
                )
                next_report += release.size_bytes // 10

    if received != release.size_bytes or digest.hexdigest() != release.sha256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"download de {model_name} não confere: {received} bytes, sha256 "
            f"{digest.hexdigest()} (esperado {release.size_bytes} bytes, {release.sha256})"
        )

    shutil.move(partial, path)
    return path


def _release(model_name: str) -> GPT2Release:
    try:
        return GPT2_RELEASES[model_name]
    except KeyError:
        raise ValueError(
            f"modelo {model_name!r} desconhecido; os disponíveis são {sorted(GPT2_RELEASES)}"
        ) from None
