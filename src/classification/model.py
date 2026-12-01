"""O GPT pré-treinado adaptado para classificar (seção 6.5): cabeça nova e camadas congeladas.

    GPTModel pré-treinado                         classificador
    ---------------------------------------       ---------------------------------------------
    embeddings + 12 blocos + norma final           os mesmos, congelados até o último bloco
    out_head: Linear(768 -> 50 257)          ->    out_head: Linear(768 -> 2), sorteada e treinável

A troca da cabeça é a única mudança de arquitetura. O corpo continua
devolvendo um vetor de 768 números por posição; antes eles viravam 50 257
logits, um por token do vocabulário, e agora viram 2, um por classe. O resto
do caminho (embeddings, atenção causal, blocos) é o mesmo da Sprint 4.

De todas as posições, só a ÚLTIMA vira a decisão (seção 6.5, figura 6.12):
com a máscara causal, é a única que atendeu à mensagem inteira. As outras
posições também ganham 2 logits, que a perda e a acurácia simplesmente não
usam. `token_index` deixa escolher outra posição -- o exercício 6.3 usa a
primeira, que só viu o próprio token.

Congelar (requires_grad = False) é dizer ao autograd que aquele peso não
recebe gradiente; o otimizador, que só anda quem tem gradiente, nunca o muda.
Três efeitos, que os experimentos medem:

- Menos parâmetros a ajustar: no livro, a cabeça, a norma final e o último
  bloco -- 7 M de 124 M. Menos chance de o conjunto pequeno (1 045 mensagens)
  desfazer o que o pré-treino aprendeu.
- Backward mais curto: o gradiente para no primeiro peso treinável de baixo
  para cima. Com só o último bloco livre, os outros 11 fazem só o forward.
- Menos memória: AdamW guarda dois números por peso TREINÁVEL.

As camadas de baixo guardam estrutura geral da língua, e as de cima, o que
é mais específico da tarefa (quadro da p. 185). Por isso o que se libera é
sempre o topo da pilha.
"""

from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn

from src.model import GPTConfig, GPTModel


def add_classification_head(model: GPTModel, num_classes: int) -> nn.Linear:
    """Troca a cabeça de saída por uma Linear de emb_dim para num_classes (listing 6.7).

    Args:
        model: o GPTModel, normalmente com pesos pré-treinados.
        num_classes: classes da tarefa; 2 para spam / não spam.

    Returns:
        A cabeça nova, já instalada em model.out_head, no device do modelo.

    Raises:
        ValueError: num_classes < 2.

    A cabeça é sorteada pelo gerador global (inicialização padrão do
    nn.Linear); o livro fixa a seed 123 logo antes. Ela tem bias, ao
    contrário da cabeça do GPT-2: o padrão do nn.Linear, e o que o livro usa.
    Um nó por classe, e não um nó só para a tarefa binária, para a perda
    continuar sendo a mesma cross-entropy do pré-treino (quadro da p. 183).

    Depois da troca, model.cfg.vocab_size continua descrevendo o vocabulário
    de ENTRADA (a tabela de tokens); a saída passa a ter num_classes colunas.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes={num_classes}: classificar pede pelo menos 2 classes")

    device = model.final_norm.scale.device
    model.out_head = nn.Linear(model.cfg.emb_dim, num_classes).to(device)
    return model.out_head


def freeze_for_classification(
    model: GPTModel,
    trainable_blocks: int | None = 1,
    train_final_norm: bool = True,
) -> None:
    """Congela o modelo e libera o topo da pilha (seção 6.5).

    Args:
        model: o GPTModel, já com a cabeça de classificação.
        trainable_blocks: quantos blocos, contando de cima, ficam treináveis.
            1 é o livro; 0 deixa só a cabeça (e a norma final, se pedida);
            None treina o modelo inteiro, embeddings inclusive (exercício 6.2).
        train_final_norm: a LayerNorm final treina junto. Ela liga o último
            bloco à cabeça; o livro a libera.

    Raises:
        ValueError: trainable_blocks fora de [0, n_layers].

    A cabeça fica sempre treinável: é a única peça que não veio do pré-treino.
    """
    n_layers = len(model.trf_blocks)
    if trainable_blocks is None:
        model.requires_grad_(True)
        return
    if not 0 <= trainable_blocks <= n_layers:
        raise ValueError(f"trainable_blocks={trainable_blocks} fora de [0, {n_layers}]")

    model.requires_grad_(False)
    model.out_head.requires_grad_(True)
    if train_final_norm:
        model.final_norm.requires_grad_(True)
    for block in model.trf_blocks[n_layers - trainable_blocks :]:
        block.requires_grad_(True)


class ParameterCount(NamedTuple):
    trainable: int
    total: int

    @property
    def fraction(self) -> float:
        return self.trainable / self.total


def count_trainable(model: nn.Module) -> ParameterCount:
    """Parâmetros treináveis e totais."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return ParameterCount(trainable, total)


def trainable_components(model: GPTModel) -> dict[str, bool]:
    """Para cada peça do GPTModel, se ela tem algum peso treinável.

    Returns:
        {"embeddings": ..., "bloco 0": ..., ..., "norma final": ..., "cabeça": ...},
        na ordem do forward -- a figura 6.10 em forma de dicionário.
    """
    def any_trainable(module: nn.Module) -> bool:
        return any(p.requires_grad for p in module.parameters())

    parts = {"embeddings": any_trainable(model.embedding)}
    for i, block in enumerate(model.trf_blocks):
        parts[f"bloco {i}"] = any_trainable(block)
    parts["norma final"] = any_trainable(model.final_norm)
    parts["cabeça"] = any_trainable(model.out_head)
    return parts


# --- Salvar e carregar o classificador --------------------------------------

CLASSIFIER_FORMAT = 1


class LoadedClassifier(NamedTuple):
    model: GPTModel
    max_length: int
    extra: dict


def save_classifier(
    path: str | Path,
    model: GPTModel,
    max_length: int,
    extra: dict | None = None,
) -> Path:
    """Grava o classificador -- o torch.save(model.state_dict()) da seção 6.8, com a arquitetura junto.

    Args:
        path: destino .pth; as pastas são criadas.
        model: o GPTModel com a cabeça de classificação.
        max_length: o tamanho das sequências do treino. Classificar um texto
            novo com outro tamanho de padding muda a última posição -- e a
            decisão (ver os experimentos).
        extra: dicionário só com tipos simples (configuração, histórico) que
            vai junto, para o arquivo se descrever sozinho.

    Returns:
        O caminho gravado.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": CLASSIFIER_FORMAT,
            "model_config": asdict(model.cfg),
            "num_classes": model.out_head.out_features,
            "max_length": max_length,
            "extra": extra or {},
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def load_classifier(path: str | Path, device: str | torch.device = "cpu") -> LoadedClassifier:
    """Remonta o classificador salvo por save_classifier, em eval().

    Como o load_checkpoint da Sprint 5: weights_only=True (o arquivo só pode
    ter tensores e tipos simples) e o gerador global volta ao estado de antes.

    Raises:
        ValueError: o arquivo não é um classificador deste formato.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != CLASSIFIER_FORMAT:
        raise ValueError(f"{path}: não é um classificador salvo por save_classifier")

    rng_state = torch.get_rng_state()
    try:
        model = GPTModel(GPTConfig(**payload["model_config"]))
        add_classification_head(model, payload["num_classes"])
        model.load_state_dict(payload["model_state_dict"])
    finally:
        torch.set_rng_state(rng_state)
    return LoadedClassifier(model.to(device).eval(), payload["max_length"], payload["extra"])
