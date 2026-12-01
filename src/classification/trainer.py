"""O laço do fine-tuning para classificação (seção 6.7).

    para cada época:
        model.train()
        para cada lote (mensagens, rótulos) do train_loader:
            1. optimizer.zero_grad()
            2. perda = cross-entropy na última posição
            3. perda.backward()        -- só até o primeiro peso congelado
            4. optimizer.step()        -- só os pesos treináveis andam
            5. a cada eval_freq passos: perdas de treino e de validação
        no fim da época: acurácias de treino e de validação

É o laço do pré-treino da Sprint 5 (figura 6.15 = figura 5.11) com três
trocas, as mesmas do train_classifier_simple do livro:

- a perda é a da classificação (classification_batch_loss), numa posição só;
- conta-se EXEMPLOS vistos, e não tokens: cada mensagem é uma decisão, e o
  número de tokens de padding não diz nada sobre o quanto o modelo treinou;
- o fim da época mede a acurácia em vez de gerar uma amostra de texto.

O laço consome o gerador global na ordem do livro -- embaralhamento de cada
época, iteradores de cada avaliação --, que é o que deixa o treino de
referência reproduzir o log da p. 197.

build_classifier e finetune_classifier juntam as seções 6.4 a 6.7 na ordem
do livro: pesos pré-treinados, seed, cabeça nova, congelamento, seed de
novo, otimizador, laço.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, NamedTuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model import GPTModel
from src.pretrained import load_pretrained_gpt2, pretrained_config

from .config import ClassificationConfig
from .metrics import LAST_TOKEN, classification_accuracy, classification_batch_loss, evaluate_classifier
from .model import add_classification_head, freeze_for_classification

Logger = Callable[[str], None]


@dataclass
class ClassificationHistory:
    """Tudo o que o fine-tuning registra, em listas paralelas.

    Por avaliação (a cada eval_freq passos):
        steps, epochs, examples_seen, train_losses, val_losses.
    Por época:
        train_accuracies, val_accuracies (sobre eval_iter lotes, como no
        livro), epoch_seconds.
    Por passo:
        batch_losses: a perda do lote que o backward usou.
    Estado para continuar:
        global_step (-1 antes do primeiro passo), total_examples.
    """

    steps: list[int] = field(default_factory=list)
    epochs: list[int] = field(default_factory=list)
    examples_seen: list[int] = field(default_factory=list)
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    train_accuracies: list[float] = field(default_factory=list)
    val_accuracies: list[float] = field(default_factory=list)
    batch_losses: list[float] = field(default_factory=list)
    epoch_seconds: list[float] = field(default_factory=list)
    global_step: int = -1
    total_examples: int = 0

    @property
    def epochs_completed(self) -> int:
        return len(self.epoch_seconds)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ClassificationHistory":
        return cls(**data)


def create_classification_optimizer(model: nn.Module, cfg: ClassificationConfig) -> torch.optim.AdamW:
    """AdamW sobre os parâmetros TREINÁVEIS, com a taxa e o weight decay da configuração.

    O livro passa model.parameters() inteiro; os congelados não recebem
    gradiente e o AdamW os pula, então o resultado é o mesmo. Passar só os
    treináveis deixa explícito o que muda, e o estado do otimizador (m e v)
    fica do tamanho da parte treinável -- 7 M de pesos em vez de 124 M.

    Raises:
        ValueError: se nenhum parâmetro estiver treinável.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("nenhum parâmetro treinável: nada para o otimizador ajustar")
    return torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int | None,
    token_index: int = LAST_TOKEN,
    history: ClassificationHistory | None = None,
    log: Logger | None = print,
) -> ClassificationHistory:
    """Ajusta o classificador por num_epochs épocas -- o train_classifier_simple do livro (listing 6.10).

    Args:
        model: o GPTModel com a cabeça de classificação e as camadas já
            congeladas, no device do treino.
        train_loader, val_loader: lotes (B, T) de Token IDs e (B,) de rótulos.
        optimizer: sobre os parâmetros treináveis.
        num_epochs: épocas NESTA chamada.
        eval_freq: avalia as perdas quando passo_global % eval_freq == 0.
        eval_iter: lotes por avaliação, nas perdas e nas acurácias; None = todos.
        token_index: posição que decide a classe.
        history: histórico anterior, para continuar a contagem.
        log: uma linha por avaliação e uma por época; None silencia.

    Returns:
        O histórico (o mesmo objeto de `history`, quando ele vier).

    Raises:
        ValueError: num_epochs negativo, eval_freq < 1 ou train_loader vazio.
    """
    if num_epochs < 0:
        raise ValueError(f"num_epochs={num_epochs} não pode ser negativo")
    if eval_freq < 1:
        raise ValueError(f"eval_freq={eval_freq} precisa ser positivo")
    if len(train_loader) == 0:
        raise ValueError("train_loader sem lotes: não há o que treinar")

    if history is None:
        history = ClassificationHistory()

    def emit(line: str) -> None:
        if log is not None:
            log(line)

    first_epoch = history.epochs_completed + 1
    for epoch in range(first_epoch, first_epoch + num_epochs):
        epoch_start = time.perf_counter()
        model.train()

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = classification_batch_loss(model, inputs, labels, token_index)
            loss.backward()
            optimizer.step()

            history.batch_losses.append(loss.item())
            history.total_examples += inputs.shape[0]
            history.global_step += 1

            if history.global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_classifier(
                    model, train_loader, val_loader, eval_iter, token_index
                )
                history.steps.append(history.global_step)
                history.epochs.append(epoch)
                history.examples_seen.append(history.total_examples)
                history.train_losses.append(train_loss)
                history.val_losses.append(val_loss)
                emit(
                    f"Época {epoch} (passo {history.global_step:06d}): "
                    f"perda de treino {train_loss:.3f}, perda de validação {val_loss:.3f}"
                )

        train_accuracy = classification_accuracy(model, train_loader, eval_iter, token_index)
        val_accuracy = classification_accuracy(model, val_loader, eval_iter, token_index)
        history.train_accuracies.append(train_accuracy)
        history.val_accuracies.append(val_accuracy)
        history.epoch_seconds.append(time.perf_counter() - epoch_start)
        emit(
            f"Acurácia de treino {train_accuracy * 100:.2f}% | "
            f"acurácia de validação {val_accuracy * 100:.2f}%"
        )

    return history


def build_classifier(cfg: ClassificationConfig, device: str | torch.device = "cpu") -> GPTModel:
    """O modelo pronto para o fine-tuning: seções 6.4 e 6.5, na ordem do livro.

    1. GPT-2 com os pesos da OpenAI (ou aleatórios, com pretrained=False);
    2. torch.manual_seed(seed) e a cabeça nova (listing 6.7);
    3. congelamento de tudo menos o topo.

    Returns:
        O GPTModel com a cabeça de classificação, no device pedido.

    Com pretrained=True, carregar os pesos não consome o gerador global (ver
    load_gpt2_from_file), e a cabeça sai igual à do livro: os logits de "Do
    you have time" da p. 188 são o teste disso. Com pretrained=False, o modelo
    aleatório é sorteado com a mesma seed, antes da cabeça.
    """
    if cfg.pretrained:
        model = load_pretrained_gpt2(cfg.model_name, cfg.drop_rate)
    else:
        torch.manual_seed(cfg.seed)
        model = GPTModel(pretrained_config(cfg.model_name, cfg.drop_rate))

    torch.manual_seed(cfg.seed)
    add_classification_head(model, cfg.num_classes)
    freeze_for_classification(model, cfg.trainable_blocks, cfg.train_final_norm)
    return model.to(device)


class ClassifierRun(NamedTuple):
    """O que finetune_classifier devolve."""

    model: GPTModel
    optimizer: torch.optim.Optimizer
    history: ClassificationHistory
    seconds: float


def finetune_classifier(
    cfg: ClassificationConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str | torch.device = "cpu",
    log: Logger | None = print,
    model: GPTModel | None = None,
) -> ClassifierRun:
    """Do GPT-2 pré-treinado ao classificador ajustado (seções 6.4 a 6.7).

    Args:
        cfg: a configuração do fine-tuning.
        train_loader, val_loader: os loaders de create_classification_loaders.
        device: onde o treino roda; a CPU é a referência do projeto.
        log: repassado a train_classifier.
        model: um modelo já montado por build_classifier, para quem quis
            medi-lo antes do treino (os exemplos do livro fazem isso); None
            monta aqui.

    Returns:
        ClassifierRun com o modelo ajustado, o otimizador, o histórico e a
        duração total.

    A seed vem de novo imediatamente antes do otimizador, como no livro
    (p. 197): o que acontecer entre a montagem e o treino -- medir a acurácia
    inicial, por exemplo, que embaralha o loader -- não muda o treino.
    """
    if model is None:
        model = build_classifier(cfg, device)

    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    optimizer = create_classification_optimizer(model, cfg)
    history = train_classifier(
        model,
        train_loader,
        val_loader,
        optimizer,
        num_epochs=cfg.num_epochs,
        eval_freq=cfg.eval_freq,
        eval_iter=cfg.eval_iter,
        token_index=cfg.token_index,
        log=log,
    )
    return ClassifierRun(model, optimizer, history, time.perf_counter() - start)
