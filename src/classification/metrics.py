"""Perda, acurácia e as demais métricas de classificação (seções 6.6 e 6.8).

    lote (B, T) --GPTModel--> logits (B, T, C) --posição token_index--> (B, C)
        --cross-entropy contra o rótulo--> perda       (o que o treino minimiza)
        --argmax--> classe prevista --== rótulo--> acurácia  (o que se quer)

A acurácia não tem gradiente: o argmax é uma escada, e mexer um pouco num
peso não muda a classe prevista na maior parte do tempo. Por isso o treino
minimiza a cross-entropy, que mede o quanto o modelo aposta na classe certa e
anda suavemente com os pesos -- é a mesma função de perda do pré-treino, só
que sobre C = 2 classes em vez de V = 50 257 tokens, e numa posição só da
sequência em vez de em todas.

Precisão, revocação e F1 (Entregável 4) saem da matriz de confusão:

                         previsto não spam   previsto spam
    de fato não spam           VN                 FP
    de fato spam               FN                 VP

    precisão  = VP / (VP + FP)   das mensagens marcadas como spam, quantas eram
    revocação = VP / (VP + FN)   dos spams que existiam, quantos foram pegos
    F1        = média harmônica das duas

No conjunto balanceado, acurácia e F1 contam quase a mesma história. Fora
dele -- 87% das mensagens reais são ham -- um falso positivo pesa muito mais
na precisão, e é por isso que o Entregável 4 avalia também as ham que o
balanceamento deixou de fora.

Como o loader_loss da Sprint 5, as funções que avaliam rodam em eval() e sem
grafo, e devolvem o modelo no modo em que o receberam. Cada chamada cria UM
iterador do loader: com shuffle=True isso consome o gerador global, exatamente
como o calc_accuracy_loader e o calc_loss_loader do livro.
"""

import math
from itertools import islice
from typing import NamedTuple, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import SupportsEncode

from .data import CLASS_NAMES, PAD_TOKEN_ID

# A posição que decide a classe: a última, a única que atendeu à sequência
# inteira (seção 6.5).
LAST_TOKEN = -1


def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def classification_logits(
    model: nn.Module, inputs: torch.Tensor, token_index: int = LAST_TOKEN
) -> torch.Tensor:
    """Os logits das classes numa posição da sequência.

    Args:
        model: o GPTModel com a cabeça de classificação.
        inputs: (B, T) Token IDs.
        token_index: a posição usada; -1 é a última (o livro), 0 a primeira.

    Returns:
        (B, num_classes).
    """
    return model(inputs.to(_device_of(model)))[:, token_index, :]


def classification_batch_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    token_index: int = LAST_TOKEN,
) -> torch.Tensor:
    """Cross-entropy de um lote, só na posição token_index -- o calc_loss_batch da seção 6.6.

    Args:
        model: o classificador.
        inputs: (B, T) Token IDs.
        labels: (B,) classes corretas.
        token_index: posição que decide a classe.

    Returns:
        Escalar com o grafo, quando o gradiente está ligado.
    """
    logits = classification_logits(model, inputs, token_index)
    return F.cross_entropy(logits, labels.to(logits.device))


class Predictions(NamedTuple):
    """O que o modelo respondeu para cada mensagem de um loader, em ordem."""

    labels: torch.Tensor  # (N,) rótulos verdadeiros
    predicted: torch.Tensor  # (N,) classe prevista (argmax)
    probabilities: torch.Tensor  # (N, C) softmax dos logits
    losses: torch.Tensor  # (N,) cross-entropy de cada mensagem


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    max_batches: int | None = None,
    token_index: int = LAST_TOKEN,
) -> Predictions:
    """Roda o classificador sobre um loader e guarda tudo, na CPU.

    Args:
        model: o classificador.
        loader: lotes (B, T) de Token IDs e (B,) de rótulos.
        max_batches: só os primeiros lotes; None = todos.
        token_index: posição que decide a classe.

    Returns:
        Predictions, uma linha por mensagem vista. Base de todas as métricas
        abaixo: com elas na mão, perda, acurácia e matriz de confusão são
        contas, sem nova passada pelo modelo.
    """
    if max_batches is not None and max_batches < 1:
        raise ValueError(f"max_batches={max_batches} precisa ser positivo ou None")

    was_training = model.training
    model.eval()
    labels, logits = [], []
    try:
        for inputs, targets in islice(loader, max_batches):
            logits.append(classification_logits(model, inputs, token_index).float().cpu())
            labels.append(targets.cpu())
    finally:
        model.train(was_training)

    if not labels:
        empty = torch.empty(0, dtype=torch.long)
        return Predictions(empty, empty, torch.empty(0, 0), torch.empty(0))

    all_labels = torch.cat(labels)
    all_logits = torch.cat(logits)
    return Predictions(
        labels=all_labels,
        predicted=all_logits.argmax(dim=-1),
        probabilities=torch.softmax(all_logits, dim=-1),
        losses=F.cross_entropy(all_logits, all_labels, reduction="none"),
    )


def classification_accuracy(
    model: nn.Module,
    loader: DataLoader,
    max_batches: int | None = None,
    token_index: int = LAST_TOKEN,
) -> float:
    """Fração de mensagens classificadas corretamente -- o calc_accuracy_loader do livro (listing 6.8).

    Returns:
        Acerto em [0, 1]; NaN se não houver mensagem nenhuma.
    """
    result = predict(model, loader, max_batches, token_index)
    if len(result.labels) == 0:
        return float("nan")
    return (result.predicted == result.labels).float().mean().item()


def classification_loss(
    model: nn.Module,
    loader: DataLoader,
    max_batches: int | None = None,
    token_index: int = LAST_TOKEN,
) -> float:
    """Cross-entropy média por mensagem -- o calc_loss_loader da seção 6.6 (listing 6.9).

    O livro tira a média das médias por lote; aqui é a média por mensagem. As
    duas coincidem quando os lotes têm o mesmo tamanho, que é o caso de todos
    os números impressos (5 lotes completos), e só a segunda é a perda média
    quando o último lote vem incompleto -- a mesma escolha do loader_loss da
    Sprint 5.
    """
    result = predict(model, loader, max_batches, token_index)
    if len(result.labels) == 0:
        return float("nan")
    return result.losses.mean().item()


def evaluate_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_batches: int | None = None,
    token_index: int = LAST_TOKEN,
) -> tuple[float, float]:
    """(perda de treino, perda de validação) -- o evaluate_model do livro, na ordem dele."""
    train_loss = classification_loss(model, train_loader, max_batches, token_index)
    val_loss = classification_loss(model, val_loader, max_batches, token_index)
    return train_loss, val_loss


def confusion_matrix(labels: torch.Tensor, predicted: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Matriz (C, C): linha = classe verdadeira, coluna = classe prevista."""
    indices = labels.long() * num_classes + predicted.long()
    return torch.bincount(indices, minlength=num_classes**2).reshape(num_classes, num_classes)


class BinaryMetrics(NamedTuple):
    """Métricas da classe positiva (spam = 1) a partir da matriz de confusão."""

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    @property
    def total(self) -> int:
        return self.true_negatives + self.false_positives + self.false_negatives + self.true_positives

    @property
    def accuracy(self) -> float:
        return _ratio(self.true_positives + self.true_negatives, self.total)

    @property
    def precision(self) -> float:
        return _ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float:
        return _ratio(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def specificity(self) -> float:
        """Das mensagens legítimas, quantas passaram: 1 - taxa de falso positivo."""
        return _ratio(self.true_negatives, self.true_negatives + self.false_positives)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if math.isnan(p) or math.isnan(r):
            return float("nan")
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else float("nan")


def binary_metrics(labels: torch.Tensor, predicted: torch.Tensor) -> BinaryMetrics:
    """Precisão, revocação e F1 da classe 1 (spam)."""
    (tn, fp), (fn, tp) = confusion_matrix(labels, predicted, 2).tolist()
    return BinaryMetrics(tn, fp, fn, tp)


def encode_for_classification(
    text: str,
    tokenizer: SupportsEncode,
    max_length: int,
    context_length: int,
    pad_token_id: int = PAD_TOKEN_ID,
) -> torch.Tensor:
    """Texto -> (1, max_length) de Token IDs, cortado e completado como no treino.

    Raises:
        ValueError: max_length maior que o contexto do modelo.
    """
    if max_length > context_length:
        raise ValueError(f"max_length={max_length} passa do context_length {context_length} do modelo")
    ids = tokenizer.encode(text)[:max_length]
    ids += [pad_token_id] * (max_length - len(ids))
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


@torch.no_grad()
def classify_text(
    model: nn.Module,
    tokenizer: SupportsEncode,
    text: str,
    max_length: int,
    class_names: Sequence[str] = CLASS_NAMES,
    token_index: int = LAST_TOKEN,
    pad_token_id: int = PAD_TOKEN_ID,
) -> tuple[str, float]:
    """Classifica um texto novo -- o classify_review do livro (listing 6.12).

    Args:
        model: o classificador.
        tokenizer: o BPETokenizer.
        text: a mensagem.
        max_length: o max_length do treino. O texto passa pelo mesmo corte e
            pelo mesmo padding das mensagens do treino.
        class_names: nome de cada classe, na ordem dos índices.
        token_index: posição que decide a classe.
        pad_token_id: Token ID do preenchimento.

    Returns:
        (nome da classe prevista, probabilidade que o modelo deu a ela).

    O livro recorta com min(max_length, contexto do modelo); aqui um
    max_length maior que o contexto é erro, porque a cabeça foi treinada lendo
    a posição max_length - 1, e recortar mudaria a posição lida em silêncio.
    """
    ids = encode_for_classification(text, tokenizer, max_length, model.context_length, pad_token_id)
    was_training = model.training
    model.eval()
    try:
        probabilities = torch.softmax(classification_logits(model, ids, token_index), dim=-1)[0]
    finally:
        model.train(was_training)
    label = int(probabilities.argmax())
    return class_names[label], probabilities[label].item()
