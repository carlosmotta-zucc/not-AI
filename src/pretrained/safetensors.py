"""Leitura (e escrita) do formato safetensors, sem a biblioteca safetensors.

O livro baixa os pesos do GPT-2 no formato em que a OpenAI os publicou, um
checkpoint do TensorFlow, e por isso pede para instalar o TensorFlow inteiro
(~500 MB) só para ler um arquivo. O projeto lê os MESMOS pesos a partir da
cópia que a OpenAI mantém no Hugging Face, em safetensors -- um formato tão
simples que cabe neste módulo:

    [ 8 bytes ][ N bytes de JSON          ][ bytes dos tensores, colados       ]
      N (u64     {"wte.weight": {"dtype":     wte.weight | wpe.weight | ...
      little-     "F32", "shape": [50257,
      endian)     768], "data_offsets":
                  [início, fim]}, ...}

O cabeçalho diz, para cada tensor, o tipo, o shape e o intervalo de bytes
dentro da área de dados. Não há pickle, então abrir o arquivo não executa
código nenhum -- a mesma preocupação que fez a Sprint 5 usar
`torch.load(weights_only=True)`.

SafetensorsFile lê o cabeçalho na abertura e cada tensor só quando pedido: o
GPT-2 small tem 523 MB, e carregar tensor a tensor direto no parâmetro de
destino mantém na memória só um tensor do arquivo por vez.

save_safetensors faz o caminho inverso. Existe para os testes montarem um
arquivo no formato da OpenAI a partir de um modelo pequeno, sem download.
"""

import json
import struct
from pathlib import Path
from typing import Iterator, Mapping

import torch

# Tamanho do campo que abre o arquivo: o comprimento do cabeçalho, u64 little-endian.
HEADER_LENGTH_BYTES = 8

# Chave reservada do cabeçalho, com metadados livres (o GPT-2 traz {"format": "pt"}).
METADATA_KEY = "__metadata__"

# Os tipos que o projeto encontra (o GPT-2 é todo F32) e o que eles viram no torch.
DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
DTYPE_NAMES = {dtype: name for name, dtype in DTYPES.items()}


class SafetensorsFile(Mapping[str, torch.Tensor]):
    """Um arquivo .safetensors visto como dicionário nome -> tensor, lido sob demanda.

    Uso:
        with SafetensorsFile("model.safetensors") as pesos:
            pesos.shape("wte.weight")      # (50257, 768), sem ler os dados
            wte = pesos["wte.weight"]      # lê só os bytes deste tensor
    """

    def __init__(self, path: str | Path) -> None:
        """Abre o arquivo e lê o cabeçalho.

        Args:
            path: o arquivo .safetensors.

        Raises:
            ValueError: o arquivo não tem a estrutura do formato (cabeçalho
                truncado, JSON inválido, intervalo de bytes fora do arquivo ou
                tipo desconhecido).
        """
        self.path = Path(path)
        self._file = open(self.path, "rb")
        try:
            self._header, self._metadata, self._data_start = _read_header(self._file, self.path)
        except Exception:
            self._file.close()
            raise

    # --- Mapping: keys, len, getitem ----------------------------------------

    def __getitem__(self, name: str) -> torch.Tensor:
        """Lê o tensor `name` do disco.

        Returns:
            Um tensor novo, dono da própria memória (não uma view do arquivo).

        Raises:
            KeyError: se o arquivo não tiver esse tensor.
        """
        entry = self._header[name]
        start, end = entry["data_offsets"]
        self._file.seek(self._data_start + start)
        raw = bytearray(self._file.read(end - start))
        if len(raw) != end - start:
            raise ValueError(f"{self.path}: arquivo truncado no tensor {name!r}")

        dtype = DTYPES[entry["dtype"]]
        shape = entry["shape"]
        if not raw:
            return torch.empty(shape, dtype=dtype)
        # frombuffer reinterpreta os bytes sem copiar; o bytearray passa a ser
        # do tensor e não é reaproveitado, então não há o que proteger.
        return torch.frombuffer(raw, dtype=dtype).reshape(shape)

    def __iter__(self) -> Iterator[str]:
        return iter(self._header)

    def __len__(self) -> int:
        return len(self._header)

    # --- Informação sem ler os dados ----------------------------------------

    def shape(self, name: str) -> tuple[int, ...]:
        """Shape do tensor, lido do cabeçalho."""
        return tuple(self._header[name]["shape"])

    def dtype(self, name: str) -> torch.dtype:
        return DTYPES[self._header[name]["dtype"]]

    def numel(self, name: str) -> int:
        total = 1
        for dim in self.shape(name):
            total *= dim
        return total

    @property
    def metadata(self) -> dict[str, str]:
        """O conteúdo da chave __metadata__ ({} se o arquivo não tiver)."""
        return dict(self._metadata)

    # --- Ciclo de vida -------------------------------------------------------

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _read_header(handle, path: Path) -> tuple[dict, dict, int]:
    """Lê e valida o cabeçalho; devolve (entradas por nome, metadados, início da área de dados)."""
    prefix = handle.read(HEADER_LENGTH_BYTES)
    if len(prefix) != HEADER_LENGTH_BYTES:
        raise ValueError(f"{path}: menor que o campo de tamanho do cabeçalho")
    (header_length,) = struct.unpack("<Q", prefix)

    raw_header = handle.read(header_length)
    if len(raw_header) != header_length:
        raise ValueError(f"{path}: cabeçalho truncado")
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: cabeçalho não é JSON válido") from error

    data_start = HEADER_LENGTH_BYTES + header_length
    handle.seek(0, 2)
    data_length = handle.tell() - data_start

    metadata = header.pop(METADATA_KEY, None) or {}
    for name, entry in header.items():
        if entry.get("dtype") not in DTYPES:
            raise ValueError(f"{path}: tensor {name!r} com tipo {entry.get('dtype')!r} desconhecido")
        start, end = entry["data_offsets"]
        if not 0 <= start <= end <= data_length:
            raise ValueError(f"{path}: tensor {name!r} aponta para fora do arquivo")
        itemsize = torch.empty((), dtype=DTYPES[entry["dtype"]]).element_size()
        numel = 1
        for dim in entry["shape"]:
            numel *= dim
        if end - start != numel * itemsize:
            raise ValueError(
                f"{path}: tensor {name!r} tem {end - start} bytes, e o shape "
                f"{entry['shape']} pede {numel * itemsize}"
            )

    return header, metadata, data_start


def read_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Lê o arquivo inteiro para um dicionário. Para arquivos pequenos e testes."""
    with SafetensorsFile(path) as weights:
        return {name: weights[name] for name in weights}


def save_safetensors(
    tensors: Mapping[str, torch.Tensor],
    path: str | Path,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Grava os tensores no formato safetensors.

    Args:
        tensors: nome -> tensor. Os tensores vão para a CPU e são gravados
            contíguos, na ordem do dicionário.
        path: destino; as pastas são criadas.
        metadata: dicionário str -> str opcional, na chave __metadata__.

    Returns:
        O caminho gravado.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, object] = {}
    if metadata:
        header[METADATA_KEY] = dict(metadata)

    blobs = []
    offset = 0
    for name, tensor in tensors.items():
        data = tensor.detach().cpu().contiguous()
        raw = data.reshape(-1).view(torch.uint8).numpy().tobytes() if data.numel() else b""
        header[name] = {
            "dtype": DTYPE_NAMES[data.dtype],
            "shape": list(data.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # O formato pede o cabeçalho alinhado a 8 bytes, completado com espaços.
    encoded += b" " * (-len(encoded) % 8)

    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for raw in blobs:
            handle.write(raw)
    return path
