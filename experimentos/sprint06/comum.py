"""Ferramentas comuns aos scripts de experimento da Sprint 6.

O relatório em markdown, a formatação de números e o estilo das figuras são os
da Sprint 4 (experimentos/sprint04/relatorio.py), como na Sprint 5. O que este
módulo acrescenta:

- RESULTS_DIR, FIGURES_DIR e save_figure apontando para esta sprint.
- DEVICE: a CPU, a máquina de referência do projeto (ver a Sprint 5).
- CLASSIFIER_PATH e book_classifier(): o classificador de spam do livro,
  treinado uma vez por livro_exemplos.py e reaproveitado pela avaliação. Se o
  arquivo não existir, o treino é refeito (~10 min em CPU).
- Checks, same_text e write_summary: o registro das comparações com o livro e
  o resumo no topo do relatório, comuns a livro_exemplos.py e livro_instrucoes.py.
- curves: perdas ou acurácias ao longo do fine-tuning, no formato das figuras
  6.16 e 6.17 do livro (épocas embaixo, exemplos vistos em cima). Serve também
  ao histórico do capítulo 7 (TrainingHistory), que tem os mesmos campos.
- INSTRUCTION_MODEL_PATH, os nomes dos arquivos de respostas e
  book_instruction_model(): o modelo ajustado por instruções do livro, gravado
  por livro_instrucoes.py e lido pelos experimentos do capítulo 7. Ao
  contrário do classificador, ele não é refeito sozinho: o treino leva cerca
  de uma hora e ~9 GB de RAM, e quem chama recebe um erro dizendo o que rodar.

As regras dos relatórios continuam as mesmas: nenhum número existe só no
gráfico, e toda figura tem, no relatório, a tabela com os valores que mostra.
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPRINT04_DIR = PROJECT_ROOT / "experimentos" / "sprint04"
sys.path.insert(0, str(SPRINT04_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

# relatorio vem antes do pyplot: é ele que escolhe o backend sem tela (Agg).
from relatorio import (  # noqa: E402,F401 - reexportados para os scripts desta sprint
    BASELINE,
    GRIDLINE,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    SERIES_COLORS,
    SURFACE,
    FIGURE_DPI,
    Report,
    legend,
    megabytes,
    new_axes,
    percent,
    thousands,
)

import matplotlib.pyplot as plt  # noqa: E402

from src.classification import (  # noqa: E402
    BOOK_CLASSIFICATION_CONFIG,
    LoadedClassifier,
    create_classification_loaders,
    finetune_classifier,
    load_classifier,
    prepare_spam_splits,
    save_classifier,
)
from src.tokenizer import BPETokenizer  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "resultados"
FIGURES_DIR = RESULTS_DIR / "figuras"

# Seed dos experimentos do projeto. Os do capítulo 6 usam a do livro (123),
# que é também a de BOOK_CLASSIFICATION_CONFIG.
SEED = 42

# Todo treino dos relatórios roda na CPU, como na Sprint 5: é nela que o
# projeto reproduz os números do livro.
DEVICE = torch.device("cpu")

# O classificador do livro, gravado por livro_exemplos.py (L7).
CLASSIFIER_PATH = PROJECT_ROOT / "checkpoints" / "sprint06-classificador-spam.pth"


def utf8_console() -> None:
    """Terminal em UTF-8: mensagens de SMS trazem emoji e acentos que o
    console do Windows (cp1252) não imprime."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def save_figure(figura: plt.Figure, name: str) -> Path:
    """Salva em resultados/figuras/<name> desta sprint e fecha a figura."""
    path = FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    figura.savefig(path, dpi=FIGURE_DPI, facecolor=SURFACE)
    plt.close(figura)
    return path


def compact(text: str, limit: int | None = None) -> str:
    """Texto numa linha, para tabela: quebras viram espaço, `|` escapado e,
    com `limit`, cortado no último espaço antes do limite."""
    text = text.replace("\n", " ").replace("|", "\\|").strip()
    if limit is not None and len(text) > limit:
        corte = text.rfind(" ", 0, limit)
        text = text[: corte if corte > 0 else limit] + " ..."
    return text


def pct(value: float, digits: int = 2) -> str:
    """Fração como percentual com vírgula: 0.9567 -> '95,67%'."""
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de 95% de Wilson para uma proporção: mais honesto que
    p ± z·√(p(1-p)/n) perto de 0 ou 1, que é onde as acurácias daqui estão."""
    if total == 0:
        return float("nan"), float("nan")
    p = correct / total
    centro = (p + z * z / (2 * total)) / (1 + z * z / total)
    margem = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centro - margem, centro + margem


def epoch_positions(steps: list[int], steps_per_epoch: int) -> list[float]:
    """Posição de cada avaliação em épocas: o passo 0 termina em 1/steps_per_epoch."""
    return [(step + 1) / steps_per_epoch for step in steps]


def curves(
    eixo: plt.Axes,
    history,
    steps_per_epoch: int,
    color: str,
    kind: str = "loss",
    label: str | None = None,
    train: bool = True,
    val: bool = True,
) -> None:
    """Treino em linha cheia, validação tracejada (o par de estilos das figuras 6.16 e 6.17).

    Args:
        history: um ClassificationHistory.
        steps_per_epoch: lotes de treino por época, para pôr as avaliações em épocas.
        kind: "loss" (uma entrada por avaliação) ou "accuracy" (uma por época).
    """
    if kind == "loss":
        x = epoch_positions(history.steps, steps_per_epoch)
        train_values, val_values = history.train_losses, history.val_losses
        eixo.set_ylabel("perda (cross-entropy)")
    else:
        x = list(range(1, len(history.train_accuracies) + 1))
        train_values = [100 * a for a in history.train_accuracies]
        val_values = [100 * a for a in history.val_accuracies]
        eixo.set_ylabel("acurácia (%)")
    prefixo = f"{label} - " if label else ""
    if train:
        eixo.plot(x, train_values, color=color, linewidth=1.6, label=f"{prefixo}treino")
    if val:
        eixo.plot(x, val_values, color=color, linewidth=1.6, linestyle="--", label=f"{prefixo}validação")
    eixo.set_xlabel("épocas")


# --- Comparação com o livro (livro_exemplos.py e livro_instrucoes.py) -------


class Checks:
    """Registro de cada comparação, para o resumo no topo do relatório."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool]] = []

    def add(self, section: str, example: str, ok: bool) -> str:
        self.rows.append((section, example, ok))
        return "sim" if ok else "**NÃO**"


def same_text(obtained: str, expected: str) -> bool:
    """Compara ignorando a quantidade de espaços e quebras de linha: o livro
    imprime os textos quebrados em linhas."""
    return obtained.split() == expected.split()


def write_summary(report: Report, checks: Checks, position: int) -> None:
    secoes: dict[str, list[bool]] = {}
    for secao, _, ok in checks.rows:
        secoes.setdefault(secao, []).append(ok)
    total = len(checks.rows)
    conferem = sum(ok for _, _, ok in checks.rows)
    linhas = [
        "## Resumo",
        "",
        f"**{conferem} de {total} comparações conferem.**",
        "",
        "| seção do livro | comparações | conferem |",
        "| -------------- | ----------- | -------- |",
    ]
    linhas += [f"| {s} | {len(oks)} | {sum(oks)} |" for s, oks in secoes.items()]
    falhas = [f"- {secao}: {exemplo}" for secao, exemplo, ok in checks.rows if not ok]
    if falhas:
        linhas += ["", "Não conferem:", *falhas]
    linhas.append("")
    report.insert(position, linhas)


def book_classifier(log=print) -> LoadedClassifier:
    """O classificador de spam do livro: lido do arquivo, ou treinado e gravado.

    Returns:
        LoadedClassifier com o modelo em eval(), o max_length do treino e o
        `extra` com a configuração e o histórico.
    """
    if CLASSIFIER_PATH.exists():
        return load_classifier(CLASSIFIER_PATH, DEVICE)

    if log is not None:
        log(f"{CLASSIFIER_PATH.name} não existe: refazendo o fine-tuning do livro (~10 min).")
    splits = prepare_spam_splits()
    torch.manual_seed(BOOK_CLASSIFICATION_CONFIG.seed)
    loaders = create_classification_loaders(splits, BPETokenizer())
    run = finetune_classifier(BOOK_CLASSIFICATION_CONFIG, loaders.train, loaders.validation, DEVICE, log=None)
    write_book_classifier(run, loaders.max_length)
    return load_classifier(CLASSIFIER_PATH, DEVICE)


def write_book_classifier(run, max_length: int) -> Path:
    """Grava o classificador do livro com a configuração e o histórico junto."""
    return save_classifier(
        CLASSIFIER_PATH,
        run.model,
        max_length,
        extra={
            "classification_config": asdict(BOOK_CLASSIFICATION_CONFIG),
            "history": run.history.to_dict(),
            "seconds": run.seconds,
        },
    )


# --- Fine-tuning por instruções (capítulo 7) ---------------------------------

# O modelo ajustado do livro, gravado por livro_instrucoes.py (L13), e as
# respostas do teste: as do modelo do livro (L14) e as do modelo com a máscara
# da instrução (instrucao_experimentos.py, I2). Os JSON ficam em resultados/,
# versionados: a avaliação (avaliacao_instrucoes.py) roda a partir deles, sem
# modelo nenhum na memória.
INSTRUCTION_MODEL_PATH = PROJECT_ROOT / "checkpoints" / "sprint06-instrucoes-gpt2-medium.pth"
BOOK_RESPONSES_NAME = "respostas-livro.json"
MASKED_RESPONSES_NAME = "respostas-mascara.json"


def book_instruction_model():
    """O modelo do livro ajustado por instruções, lido de INSTRUCTION_MODEL_PATH.

    Returns:
        LoadedInstructionModel (modelo em eval(), configuração, histórico).

    Raises:
        SystemExit: o arquivo não existe -- rode livro_instrucoes.py antes.
    """
    from src.instruction import load_instruction_model

    if not INSTRUCTION_MODEL_PATH.exists():
        raise SystemExit(
            f"{INSTRUCTION_MODEL_PATH.name} não existe. Rode antes "
            "`python experimentos/sprint06/livro_instrucoes.py` (~1h30, ~9 GB de RAM)."
        )
    return load_instruction_model(INSTRUCTION_MODEL_PATH, DEVICE)


def free_memory() -> None:
    """Devolve ao sistema o que os modelos apagados ocupavam.

    O GPT-2 medium tem 1,6 GB de pesos e, no treino, outros 4,9 GB de
    gradiente e estado do AdamW; os scripts do capítulo 7 apagam cada um antes
    de carregar o próximo, para nunca haver dois na memória.
    """
    import gc

    gc.collect()

