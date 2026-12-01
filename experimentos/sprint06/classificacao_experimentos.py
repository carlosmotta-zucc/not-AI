"""Experimentos do fine-tuning para classificação (Entregável 3).

Pergunta geral: o que, no fine-tuning do capítulo 6, é responsável pelo
resultado? Três decisões do livro são testadas, uma de cada vez, com o resto
igual ao BOOK_CLASSIFICATION_CONFIG (mesma divisão, mesma seed, 5 épocas):

F1  Quais camadas treinar: só a cabeça, cabeça + norma final, o último bloco
    (o livro) ou o modelo inteiro (exercício 6.2). Acurácia, custo e quantos
    parâmetros mudam.
F2  Qual posição decide a classe: a última (o livro) ou a primeira
    (exercício 6.3). E um classificador trivial que só olha o primeiro token,
    para saber o quanto a primeira posição consegue dizer sozinha.
F3  De onde partir: os pesos da OpenAI ou pesos aleatórios -- com o
    congelamento do livro e com o modelo inteiro treinável. É a comparação
    entre adaptar um modelo pré-treinado e treinar do zero.

Todas as acurácias são sobre os conjuntos inteiros (o histórico do treino usa
5 lotes). O F1 e o "intervalo de 95%" do teste são da classe spam e do método
de Wilson: com 300 mensagens, uma diferença de 1 ponto percentual são 3
mensagens, e o intervalo mostra o que é ruído.

O fine-tuning do livro (F1, "último bloco") é lido de
checkpoints/sprint06-classificador-spam.pth, gravado por livro_exemplos.py;
sem o arquivo, é refeito. Cada uma das outras 6 variantes leva de 7 a 25 min
em CPU: o script inteiro, ~1h30.

Uso:
    python experimentos/sprint06/classificacao_experimentos.py
    python experimentos/sprint06/classificacao_experimentos.py --rapido   # 1 época, 20 lotes: só confere que roda
"""

import argparse
import math
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comum  # noqa: E402
from comum import (  # noqa: E402
    DEVICE,
    SERIES_COLORS,
    Report,
    book_classifier,
    curves,
    legend,
    new_axes,
    pct,
    save_figure,
    thousands,
    utf8_console,
    wilson_interval,
)
from src.classification import (  # noqa: E402
    BOOK_CLASSIFICATION_CONFIG,
    ClassificationConfig,
    ClassificationHistory,
    binary_metrics,
    classification_accuracy,
    count_trainable,
    create_classification_loaders,
    finetune_classifier,
    freeze_for_classification,
    predict,
    prepare_spam_splits,
)
from src.tokenizer import BPETokenizer  # noqa: E402

# As variantes do F1, do topo da pilha para baixo. "último bloco" é o livro.
TRAINABLE_VARIANTS = {
    "só a cabeça": dict(trainable_blocks=0, train_final_norm=False),
    "cabeça + norma final": dict(trainable_blocks=0, train_final_norm=True),
    "último bloco (livro)": dict(trainable_blocks=1, train_final_norm=True),
    "modelo inteiro (ex. 6.2)": dict(trainable_blocks=None),
}
BOOK_VARIANT = "último bloco (livro)"

BYTES_PER_FLOAT32 = 4


@dataclass
class Result:
    """Uma variante treinada e medida."""

    name: str
    cfg: ClassificationConfig
    history: ClassificationHistory
    seconds: float
    trainable: int
    total: int
    train_accuracy: float
    val_accuracy: float
    test_accuracy: float
    test_f1: float
    test_errors: int
    test_size: int


def fraction(value: float) -> str:
    """Percentual com casas suficientes para frações minúsculas (a cabeça é 0,0012% do modelo)."""
    return pct(value, 2 if value >= 1e-3 else 4)


def state_size(trainable: int) -> str:
    """Memória dos dois momentos do AdamW (m e v) para os parâmetros treináveis."""
    total = 2 * trainable * BYTES_PER_FLOAT32
    return f"{total / 2**20:.0f} MB" if total >= 2**20 else f"{total / 2**10:.0f} kB"


def measure(name: str, cfg: ClassificationConfig, model, history, seconds: float, loaders) -> Result:
    """Acurácias nos três conjuntos inteiros e F1 do teste."""
    contagem = count_trainable(model)
    teste = predict(model, loaders.test, token_index=cfg.token_index)
    metricas = binary_metrics(teste.labels, teste.predicted)
    return Result(
        name=name,
        cfg=cfg,
        history=history,
        seconds=seconds,
        trainable=contagem.trainable,
        total=contagem.total,
        train_accuracy=classification_accuracy(model, loaders.train, token_index=cfg.token_index),
        val_accuracy=classification_accuracy(model, loaders.validation, token_index=cfg.token_index),
        test_accuracy=metricas.accuracy,
        test_f1=metricas.f1,
        test_errors=metricas.false_positives + metricas.false_negatives,
        test_size=metricas.total,
    )


def train_variant(name: str, cfg: ClassificationConfig, loaders) -> Result:
    print(f"\n=== {name} ===")
    run = finetune_classifier(cfg, loaders.train, loaders.validation, DEVICE)
    return measure(name, cfg, run.model, run.history, run.seconds, loaders)


def book_variant(loaders, rapido: bool) -> Result:
    """O fine-tuning do livro, lido do arquivo de livro_exemplos.py."""
    if rapido:
        return train_variant(BOOK_VARIANT, quick(BOOK_CLASSIFICATION_CONFIG), loaders)
    salvo = book_classifier()
    freeze_for_classification(salvo.model, 1, True)  # o arquivo não guarda requires_grad
    historico = ClassificationHistory.from_dict(salvo.extra["history"])
    return measure(BOOK_VARIANT, BOOK_CLASSIFICATION_CONFIG, salvo.model, historico, salvo.extra["seconds"], loaders)


def quick(cfg: ClassificationConfig) -> ClassificationConfig:
    """--rapido: 1 época e avaliação esparsa, só para conferir que o script roda."""
    return replace(cfg, num_epochs=1, eval_freq=10, eval_iter=2)


def accuracy_row(r: Result) -> list[str]:
    acertos = round(r.test_accuracy * r.test_size)
    baixo, alto = wilson_interval(acertos, r.test_size)
    return [
        r.name,
        pct(r.train_accuracy),
        pct(r.val_accuracy),
        pct(r.test_accuracy),
        f"{pct(baixo, 1)} a {pct(alto, 1)}",
        f"{r.test_f1:.3f}" if not math.isnan(r.test_f1) else "indefinido",
        str(r.test_errors),
    ]


ACCURACY_HEADERS = ["variante", "treino", "validação", "teste", "IC 95% do teste", "F1 (teste)", "erros no teste"]


def experiment_f1(report: Report, loaders, rapido: bool) -> dict[str, Result]:
    report.write("## F1 - Quais camadas treinar")
    report.write()
    report.write(
        "**Pergunta:** o livro libera a cabeça, a norma final e o último bloco "
        "(figura 6.10). O que se perde liberando menos, e o que se ganha "
        "liberando o modelo inteiro (exercício 6.2)?"
    )
    report.write()
    report.write(
        "**Configuração:** `BOOK_CLASSIFICATION_CONFIG` com `trainable_blocks` "
        "e `train_final_norm` variando; mesma cabeça inicial (seed 123), mesma "
        "ordem dos lotes."
    )
    report.write()

    resultados = {}
    for nome, campos in TRAINABLE_VARIANTS.items():
        if nome == BOOK_VARIANT:
            resultados[nome] = book_variant(loaders, rapido)
            continue
        cfg = replace(BOOK_CLASSIFICATION_CONFIG, **campos)
        resultados[nome] = train_variant(nome, quick(cfg) if rapido else cfg, loaders)

    linhas = []
    for r in resultados.values():
        passos = len(r.history.batch_losses)
        linhas.append(
            [
                r.name,
                thousands(r.trainable),
                fraction(r.trainable / r.total),
                state_size(r.trainable),
                f"{r.seconds / 60:.1f} min",
                f"{1000 * sum(r.history.epoch_seconds) / max(passos, 1):.0f} ms",
                f"{r.history.val_losses[-1]:.3f}",
            ]
        )
    report.table(
        ["variante", "parâmetros treináveis", "do total", "estado do AdamW", "tempo do fine-tuning",
         "por passo (com avaliações)", "perda de validação final"],
        linhas,
    )
    report.table(ACCURACY_HEADERS, [accuracy_row(r) for r in resultados.values()])
    livro_62 = comum.pct(0.9667)
    report.write(
        f"Referência do livro (apêndice C): {livro_62} de teste com o modelo inteiro "
        f"(exercício 6.2) e 95,67% com o último bloco."
    )
    report.write()

    passos_por_epoca = len(loaders.train)
    figura, eixo = new_axes(7.0, 3.8)
    for cor, r in zip(SERIES_COLORS, resultados.values()):
        curves(eixo, r.history, passos_por_epoca, cor, kind="loss", label=r.name, train=False)
    eixo.set_ylim(bottom=0)
    eixo.set_title("Perda de validação (5 lotes) por camadas treináveis", fontsize=10)
    legend(eixo, loc="upper right")
    report.figure(save_figure(figura, "classificacao-camadas-perda.png"), "Perda de validação por variante")

    figura, eixo = new_axes(7.0, 3.6)
    xs = [r.trainable for r in resultados.values()]
    ys = [100 * r.test_accuracy for r in resultados.values()]
    eixo.plot(xs, ys, color=SERIES_COLORS[0], marker="o", linewidth=1.4)
    for r, x, y in zip(resultados.values(), xs, ys):
        eixo.annotate(r.name, (x, y), textcoords="offset points", xytext=(4, -12), fontsize=8)
    eixo.set_xscale("log")
    eixo.set_xlabel("parâmetros treináveis (escala log)")
    eixo.set_ylabel("acurácia de teste (%)")
    eixo.set_title("Acurácia de teste x parâmetros treináveis", fontsize=10)
    report.figure(save_figure(figura, "classificacao-camadas-acuracia.png"), "Acurácia de teste por parâmetros treináveis")
    report.write("Os valores das duas figuras são os das tabelas acima e do histórico de cada variante:")
    report.write()
    report.table(
        ["variante"] + [f"época {e}" for e in range(1, len(next(iter(resultados.values())).history.val_accuracies) + 1)],
        [[r.name] + [pct(a, 1) for a in r.history.val_accuracies] for r in resultados.values()],
    )
    return resultados


def first_token_baseline(splits, bpe: BPETokenizer) -> tuple[float, int, int]:
    """Classifica pela classe mais comum, no treino, do PRIMEIRO token da mensagem.

    Returns:
        (acurácia de teste, primeiros tokens distintos no treino, mensagens de
        teste cujo primeiro token nunca apareceu no treino).
    """
    por_token: dict[int, Counter] = {}
    for exemplo in splits.train:
        por_token.setdefault(bpe.encode(exemplo.text)[0], Counter())[exemplo.label] += 1
    geral = Counter(e.label for e in splits.train).most_common(1)[0][0]

    acertos = desconhecidos = 0
    for exemplo in splits.test:
        contagem = por_token.get(bpe.encode(exemplo.text)[0])
        if contagem is None:
            desconhecidos += 1
            previsto = geral
        else:
            previsto = max(sorted(contagem), key=contagem.__getitem__)
        acertos += previsto == exemplo.label
    return acertos / len(splits.test), len(por_token), desconhecidos


def experiment_f2(report: Report, loaders, splits, bpe, livro_result: Result, rapido: bool) -> Result:
    report.write("## F2 - Qual posição decide a classe")
    report.write()
    report.write(
        "**Pergunta:** o livro lê a última posição porque, com a máscara causal, "
        "é a única que viu a mensagem inteira (figura 6.12). Quanto isso vale? O "
        "exercício 6.3 treina lendo a primeira."
    )
    report.write()
    cfg = replace(BOOK_CLASSIFICATION_CONFIG, token_index=0)
    primeiro = train_variant("primeiro token (ex. 6.3)", quick(cfg) if rapido else cfg, loaders)
    baseline, distintos, desconhecidos = first_token_baseline(splits, bpe)

    report.table(ACCURACY_HEADERS, [accuracy_row(livro_result), accuracy_row(primeiro)])
    report.write(
        f"Referência do livro (apêndice C): 75,00% de teste lendo o primeiro token. "
        f"**Classificador trivial pelo primeiro token** (a classe mais comum, no "
        f"treino, das mensagens que começam com aquele token): {pct(baseline)} de "
        f"teste. O treino tem {distintos} primeiros tokens distintos, e "
        f"{desconhecidos} das {len(splits.test)} mensagens de teste começam com um "
        "token que o treino nunca viu (essas recebem a classe majoritária)."
    )
    report.write()

    pad = loaders.train.dataset
    pad = getattr(pad, "dataset", pad)  # --rapido embrulha o treino num Subset
    completas = sum(length == pad.max_length for length in pad.lengths)
    report.write(
        f"Com o padding até {pad.max_length} tokens, a última posição é um "
        f"`<|endoftext|>` em {thousands(len(pad.lengths) - completas)} das "
        f"{thousands(len(pad.lengths))} mensagens de treino: só "
        f"{completas} {'preenche' if completas == 1 else 'preenchem'} a janela. A decisão sai, quase sempre, do vetor "
        "de um token de padding que atendeu à mensagem inteira."
    )
    report.write()
    return primeiro


def experiment_f3(report: Report, loaders, livro_result: Result, modelo_inteiro: Result, rapido: bool) -> dict[str, Result]:
    report.write("## F3 - De onde partir: pesos pré-treinados ou aleatórios")
    report.write()
    report.write(
        "**Pergunta:** quanto do resultado vem do pré-treino? A mesma "
        "arquitetura, os mesmos dados e o mesmo treino, partindo de pesos "
        "aleatórios (`pretrained=False`, seed 123)."
    )
    report.write()
    resultados = {}
    for nome, campos in {
        "aleatório, último bloco": dict(pretrained=False),
        "aleatório, modelo inteiro": dict(pretrained=False, trainable_blocks=None),
    }.items():
        cfg = replace(BOOK_CLASSIFICATION_CONFIG, **campos)
        resultados[nome] = train_variant(nome, quick(cfg) if rapido else cfg, loaders)

    todos = {
        "pré-treinado, último bloco (livro)": livro_result,
        "pré-treinado, modelo inteiro": modelo_inteiro,
        **resultados,
    }
    report.table(ACCURACY_HEADERS, [[nome] + accuracy_row(r)[1:] for nome, r in todos.items()])
    report.table(
        ["variante", "parâmetros treináveis", "perda de validação: início", "fim", "tempo"],
        [
            [nome, thousands(r.trainable), f"{r.history.val_losses[0]:.3f}", f"{r.history.val_losses[-1]:.3f}",
             f"{r.seconds / 60:.1f} min"]
            for nome, r in todos.items()
        ],
    )

    passos_por_epoca = len(loaders.train)
    figura, eixo = new_axes(7.0, 3.8)
    for cor, (nome, r) in zip(SERIES_COLORS, todos.items()):
        curves(eixo, r.history, passos_por_epoca, cor, kind="accuracy", label=nome, train=False)
    eixo.set_ylim(40, 101)
    eixo.set_title("Acurácia de validação (5 lotes): pré-treinado x aleatório", fontsize=10)
    legend(eixo, loc="lower right")
    report.figure(save_figure(figura, "classificacao-pretreino.png"), "Acurácia de validação, pré-treinado x aleatório")
    report.table(
        ["variante"] + [f"época {e}" for e in range(1, len(livro_result.history.val_accuracies) + 1)],
        [[nome] + [pct(a, 1) for a in r.history.val_accuracies] for nome, r in todos.items()],
    )
    return resultados


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true", help="1 época e 20 lotes; resultados numa pasta temporária")
    args = parser.parse_args()
    utf8_console()

    if args.rapido:
        comum.RESULTS_DIR = Path(tempfile.mkdtemp())
        comum.FIGURES_DIR = comum.RESULTS_DIR / "figuras"
    report = Report(comum.RESULTS_DIR / "classificacao.md")
    inicio = time.perf_counter()
    bpe = BPETokenizer()

    splits = prepare_spam_splits()
    torch.manual_seed(BOOK_CLASSIFICATION_CONFIG.seed)
    loaders = create_classification_loaders(splits, bpe)
    if args.rapido:
        loaders = loaders._replace(
            train=DataLoader(Subset(loaders.train.dataset, range(160)), batch_size=8, shuffle=True, drop_last=True),
            validation=DataLoader(Subset(loaders.validation.dataset, range(40)), batch_size=8),
            test=DataLoader(Subset(loaders.test.dataset, range(40)), batch_size=8),
        )

    report.write("# Sprint 6 - Experimentos do fine-tuning para classificação (Entregável 3)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/classificacao_experimentos.py`. Não editar à mão: rode o script novamente."
    )
    report.write()
    report.write(
        f"Base de todas as variantes: `BOOK_CLASSIFICATION_CONFIG` (GPT-2 small, lr "
        f"{BOOK_CLASSIFICATION_CONFIG.learning_rate:g}, {BOOK_CLASSIFICATION_CONFIG.num_epochs} "
        f"épocas, lotes de {BOOK_CLASSIFICATION_CONFIG.batch_size}, seed 123), divisão do livro "
        f"({len(splits.train)} / {len(splits.validation)} / {len(splits.test)} mensagens), "
        "CPU. Acurácias nos conjuntos inteiros."
    )
    report.write()

    camadas = experiment_f1(report, loaders, args.rapido)
    livro_result = camadas[BOOK_VARIANT]
    experiment_f2(report, loaders, splits, bpe, livro_result, args.rapido)
    experiment_f3(report, loaders, livro_result, camadas["modelo inteiro (ex. 6.2)"], args.rapido)

    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    report.save()
    print(f"\nRelatório: {report.path}")


if __name__ == "__main__":
    main()
