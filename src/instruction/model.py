"""Salvar e carregar o modelo ajustado por instruções (fim da seção 7.7).

O livro grava só o state_dict (gpt2-medium355M-sft.pth) e, para usar depois,
pede para remontar o GPTModel com a mesma configuração à mão. Aqui o arquivo
leva junto a arquitetura, a configuração do fine-tuning e o histórico, no
mesmo espírito do save_checkpoint da Sprint 5 e do save_classifier do
capítulo 6: o arquivo se descreve sozinho.

Sem o estado do otimizador: o AdamW do medium tem o dobro do tamanho dos
pesos (~3,2 GB), e o modelo salvo é para gerar respostas, não para retomar o
treino.
"""

from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import torch

from src.model import GPTConfig, GPTModel
from src.training import TrainingHistory

from .config import InstructionConfig

INSTRUCTION_MODEL_FORMAT = 1


class LoadedInstructionModel(NamedTuple):
    model: GPTModel
    config: InstructionConfig
    history: TrainingHistory | None
    extra: dict


def save_instruction_model(
    path: str | Path,
    model: GPTModel,
    cfg: InstructionConfig,
    history: TrainingHistory | None = None,
    extra: dict | None = None,
) -> Path:
    """Grava o modelo ajustado com a arquitetura, a configuração e o histórico.

    Args:
        path: destino .pth; as pastas são criadas.
        model: o GPTModel ajustado.
        cfg: a configuração com que ele foi ajustado.
        history: o histórico do treino, se houver.
        extra: dicionário só com tipos simples (tempo de treino, por exemplo).

    Returns:
        O caminho gravado.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": INSTRUCTION_MODEL_FORMAT,
            "model_config": asdict(model.cfg),
            "instruction_config": asdict(cfg),
            "history": history.to_dict() if history is not None else None,
            "extra": extra or {},
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def load_instruction_model(path: str | Path, device: str | torch.device = "cpu") -> LoadedInstructionModel:
    """Remonta o modelo salvo por save_instruction_model, em eval().

    weights_only=True, como nas cargas das sprints anteriores: o arquivo só
    pode ter tensores e tipos simples. mmap=True lê os tensores do disco sob
    demanda, em vez de ter o arquivo inteiro (1,6 GB no medium) na memória ao
    lado do modelo. O gerador global volta ao estado de antes: o construtor
    sorteia pesos que a carga sobrescreve.

    Raises:
        ValueError: o arquivo não é um modelo salvo por save_instruction_model.
    """
    payload = torch.load(path, map_location=device, weights_only=True, mmap=True)
    if not isinstance(payload, dict) or payload.get("format_version") != INSTRUCTION_MODEL_FORMAT:
        raise ValueError(f"{path}: não é um modelo salvo por save_instruction_model")

    rng_state = torch.get_rng_state()
    try:
        model = GPTModel(GPTConfig(**payload["model_config"]))
        model.load_state_dict(payload["model_state_dict"])
    finally:
        torch.set_rng_state(rng_state)

    history = payload["history"]
    return LoadedInstructionModel(
        model.to(device).eval(),
        InstructionConfig(**payload["instruction_config"]),
        TrainingHistory.from_dict(history) if history is not None else None,
        payload["extra"],
    )
