"""O fine-tuning por instruções (seção 7.6): o laço do pré-treino, com outra régua.

    GPT-2 medium com os pesos da OpenAI (src/pretrained/)
      -> torch.manual_seed(123) e AdamW sobre TODOS os pesos
      -> train_model da Sprint 5, sem mudar uma linha do laço:
           cross-entropy em todas as posições (as -100 ignoradas),
           avaliação a cada 5 passos, amostra gulosa no fim de cada época

O livro faz exatamente isso: importa o train_model_simple do capítulo 5 e o
chama de novo (p. 230). O que muda em relação ao pré-treino está todo nos
dados -- o formato do prompt, o padding por lote, os -100 nos alvos -- e não
no laço. A perda de cada lote também é a mesma (batch_loss da Sprint 5):
F.cross_entropy já ignora os alvos -100 por padrão e tira a média só sobre os
tokens que contam.

O que NÃO dá para reaproveitar como está é a avaliação. O loader_loss da
Sprint 5 junta os lotes ponderando cada um por targets.numel(). Com lotes de
comprimento fixo e sem -100 (o pré-treino), isso é a perda média por token e
coincide com o livro. No capítulo 7 não coincide, por dois motivos:

- os lotes têm comprimentos diferentes (8 x 61, 8 x 76, ...), então pesos
  diferentes;
- numel() conta também as posições -100, que não entraram na média do lote.

O calc_loss_loader do livro tira a média simples das perdas dos lotes. É o
que instruction_loader_loss faz, e é só com ela que as perdas iniciais da
p. 230 (3,825908660888672 e 3,7619335651397705) saem iguais. O train_model
recebe essa régua pelo parâmetro evaluator.
"""

import time
from itertools import islice
from typing import Callable, NamedTuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.generation import SupportsTokenizer
from src.model import GPTModel
from src.pretrained import load_pretrained_gpt2
from src.training import TrainingHistory, batch_loss, train_model

from .config import InstructionConfig
from .data import InstructionLoaders

Logger = Callable[[str], None]


@torch.no_grad()
def instruction_loader_loss(model: nn.Module, loader: DataLoader, max_batches: int | None = None) -> float:
    """Média simples das perdas dos lotes -- o calc_loss_loader do livro.

    Args:
        model: o GPTModel.
        loader: lotes (entradas, alvos) do collate do capítulo 7, com -100
            nos alvos que não contam.
        max_batches: usa só os primeiros lotes (o eval_iter); None = todos.

    Returns:
        A média das perdas por lote; NaN se não houver lote.

    Raises:
        ValueError: se max_batches < 1.

    Cada perda de lote já é a média sobre os seus tokens válidos (batch_loss).
    A média aqui é sobre lotes, sem peso: um lote curto conta o mesmo que um
    longo. Não é a perda média por token do conjunto -- é a conta do livro,
    escolhida para os números do capítulo serem reproduzíveis. Como o
    loader_loss da Sprint 5, roda em eval(), cria um iterador só e devolve o
    modo original.
    """
    if max_batches is not None and max_batches < 1:
        raise ValueError(f"max_batches={max_batches} precisa ser positivo ou None")

    was_training = model.training
    model.eval()
    losses = []
    try:
        for inputs, targets in islice(loader, max_batches):
            losses.append(batch_loss(model, inputs, targets).item())
    finally:
        model.train(was_training)

    if not losses:
        return float("nan")
    return sum(losses) / len(losses)


def evaluate_instruction(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Perdas de treino e de validação com a média do livro -- o evaluator do train_model.

    Treino antes de validação, como no evaluate da Sprint 5: a ordem decide
    em que ponto do gerador global o iterador embaralhado do treino é criado.
    """
    train_loss = instruction_loader_loss(model, train_loader, max_batches)
    val_loss = instruction_loader_loss(model, val_loader, max_batches)
    return train_loss, val_loss


def create_instruction_optimizer(model: nn.Module, cfg: InstructionConfig) -> torch.optim.AdamW:
    """O AdamW do listing 7.8, sobre todos os parâmetros.

    Ao contrário do capítulo 6, nada é congelado: os 406 M de pesos do medium
    (355 M mais a cópia da tabela de tokens na cabeça) treinam. Em float32,
    pesos, gradiente e as duas médias do AdamW somam ~6,5 GB antes das
    ativações -- é o que faz deste o treino mais pesado do projeto em CPU.
    """
    return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


class InstructionRun(NamedTuple):
    """O que finetune_instruction devolve."""

    model: GPTModel
    optimizer: torch.optim.Optimizer
    history: TrainingHistory
    seconds: float


def finetune_instruction(
    cfg: InstructionConfig,
    loaders: InstructionLoaders,
    tokenizer: SupportsTokenizer,
    start_context: str,
    device: str | torch.device = "cpu",
    log: Logger | None = print,
    model: GPTModel | None = None,
) -> InstructionRun:
    """Do GPT-2 pré-treinado ao modelo que segue instruções (seções 7.5 e 7.6).

    Args:
        cfg: a configuração do fine-tuning.
        loaders: os loaders de create_instruction_loaders (o de teste não é usado).
        tokenizer: o BPETokenizer, para a amostra do fim de cada época.
        start_context: o prompt da amostra; o livro usa format_input(val_data[0]).
        device: onde o treino roda; a CPU é a referência do projeto.
        log: repassado a train_model.
        model: um modelo já carregado, para quem quis medi-lo antes do treino
            (os exemplos do livro fazem isso); None carrega aqui.

    Returns:
        InstructionRun com o modelo ajustado, o otimizador, o histórico e a
        duração total.

    A seed vem imediatamente antes do otimizador, como no listing 7.8: o que
    acontecer entre a carga e o treino -- medir as perdas iniciais, que
    embaralha o loader de treino -- não muda o treino. Carregar os pesos não
    consome o gerador global (load_gpt2_from_file).
    """
    if model is None:
        model = load_pretrained_gpt2(cfg.model_name, cfg.drop_rate, device)
    model.to(device)

    start = time.perf_counter()
    torch.manual_seed(cfg.seed)
    optimizer = create_instruction_optimizer(model, cfg)
    history = train_model(
        model,
        loaders.train,
        loaders.validation,
        optimizer,
        num_epochs=cfg.num_epochs,
        eval_freq=cfg.eval_freq,
        eval_iter=cfg.eval_iter,
        tokenizer=tokenizer,
        start_context=start_context,
        sample_tokens=cfg.sample_tokens,
        log=log,
        evaluator=evaluate_instruction,
    )
    return InstructionRun(model, optimizer, history, time.perf_counter() - start)
