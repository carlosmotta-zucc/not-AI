"""Avaliação do classificador de spam depois do fine-tuning (Entregável 4).

O classificador avaliado é o do livro (BOOK_CLASSIFICATION_CONFIG), lido de
checkpoints/sprint06-classificador-spam.pth, gravado por livro_exemplos.py (ou
treinado de novo, se o arquivo não existir). Nenhuma das mensagens avaliadas
aqui entrou no treino.

A1  Antes x depois: o mesmo modelo antes do ajuste (corpo pré-treinado, cabeça
    sorteada) e depois, em treino, validação e teste -- acurácia, precisão,
    revocação, F1, especificidade, matriz de confusão.
A2  Confiança: a probabilidade de spam que o modelo dá a cada mensagem de
    teste, antes e depois; e se a confiança acompanha o acerto (calibração).
A3  Os erros do teste, um a um.
A4  Fora do conjunto balanceado: as 4 078 mensagens ham que o balanceamento
    descartou -- texto real, nunca visto -- e a precisão que o classificador
    teria na proporção real de spam (13,4%).
A5  O padding na hora de classificar: a mesma mensagem com padding até 120
    tokens (o do treino), até outros tamanhos, ou sem padding nenhum.
A6  Mensagens novas, escritas para o teste, inclusive em português.
A7  Conteúdo ou comprimento? As spam do conjunto são, em média, duas vezes
    mais longas que as ham. O acerto do classificador nos casos em que o
    comprimento engana: spam curta e ham longa.
A8  Mensagens repetidas: o conjunto tem cópias exatas da mesma mensagem, e
    algumas caem no treino e no teste ao mesmo tempo. As métricas só sobre as
    mensagens que o treino não contém.

Uso:
    python experimentos/sprint06/avaliacao_experimentos.py      # ~15 min em CPU
"""

import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comum import (  # noqa: E402
    DEVICE,
    RESULTS_DIR,
    SERIES_COLORS,
    Report,
    book_classifier,
    compact,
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
    CLASS_NAMES,
    ClassificationDataset,
    binary_metrics,
    build_classifier,
    classify_text,
    confusion_matrix,
    create_classification_loaders,
    examples_loader,
    load_sms_spam,
    predict,
    prepare_spam_splits,
)
from src.tokenizer import BPETokenizer  # noqa: E402

RESULTS_PATH = RESULTS_DIR / "avaliacao.md"

# Proporção real de spam no SMS Spam Collection: 747 de 5 572.
REAL_SPAM_RATE = 747 / 5572

# Tamanhos de padding da A5. 120 é o do treino; 1 024, o contexto do GPT-2.
PADDING_LENGTHS = (120, 160, 256, 512, 1024)

CONFIDENCE_BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0001)

# A6: mensagens escritas para o teste (nenhuma está no conjunto de dados).
# O rótulo é o esperado por quem escreveu; o modelo não o vê.
NEW_MESSAGES = [
    ("You are a winner you have been specially selected to receive $1000 cash or a $2000 award.", "spam"),
    ("Hey, just wanted to check if we're still on for dinner tonight? Let me know!", "not spam"),
    ("Congratulations! Your number was selected for a FREE cruise. Reply YES to claim now.", "spam"),
    ("URGENT: your bank account has been suspended. Verify your details at secure-login.example.com", "spam"),
    ("Your package could not be delivered. Pay the $1.99 fee here to reschedule: bit.ly/x7a2", "spam"),
    ("WIN a brand new iPhone! Text WIN to 80085 now. T&Cs apply.", "spam"),
    ("You won a free cruise! Reply YES", "spam"),
    ("Can you pick up some milk on your way home?", "not spam"),
    ("I'm free tonight if you want to grab a pizza", "not spam"),
    ("Call me when you get this, it's urgent", "not spam"),
    ("ok see you at 7", "not spam"),
    ("Parabéns! Você foi selecionado para ganhar um prêmio de R$ 1.000. Responda SIM para resgatar.", "spam"),
    ("Oi, você vem jantar hoje? Me avisa.", "not spam"),
]


def metrics_row(nome: str, labels, predicted, losses=None) -> list[str]:
    m = binary_metrics(labels, predicted)
    return [
        nome,
        pct(m.accuracy),
        pct(m.precision) if not math.isnan(m.precision) else "indefinida",
        pct(m.recall),
        f"{m.f1:.3f}" if not math.isnan(m.f1) else "indefinido",
        pct(m.specificity),
        f"{losses.mean().item():.3f}" if losses is not None else "-",
    ]


METRICS_HEADERS = ["conjunto", "acurácia", "precisão", "revocação", "F1", "especificidade", "perda média"]


def length_rule(splits, bpe: BPETokenizer) -> tuple[int, torch.Tensor, torch.Tensor]:
    """A regra mais simples que o conjunto permite: spam se a mensagem tiver mais
    de c tokens, com c escolhido para acertar o máximo no TREINO.

    Returns:
        (limiar c, rótulos do teste, previsões da regra no teste).
    """
    treino = [(len(bpe.encode(e.text)), e.label) for e in splits.train]
    limiar = max(range(1, 121), key=lambda c: sum((n > c) == bool(rotulo) for n, rotulo in treino))
    rotulos = torch.tensor([e.label for e in splits.test])
    previstos = torch.tensor([int(len(bpe.encode(e.text)) > limiar) for e in splits.test])
    return limiar, rotulos, previstos


def experiment_a1(report: Report, antes, depois, loaders, splits, bpe):
    report.write("## A1 - Antes x depois do fine-tuning")
    report.write()
    report.write(
        "**Pergunta:** o que o fine-tuning mudou, medido em mensagens que ele não "
        "usou? \"Antes\" é o modelo da seção 6.5: corpo pré-treinado e cabeça "
        "sorteada (seed 123), sem nenhum passo de treino. \"Depois\" é o "
        "classificador do livro. Conjuntos inteiros; spam é a classe positiva."
    )
    report.write()
    previsoes = {}
    linhas = []
    for nome_modelo, modelo in (("antes", antes), ("depois", depois)):
        for nome, loader in (("treino", loaders.train), ("validação", loaders.validation), ("teste", loaders.test)):
            p = predict(modelo, loader)
            previsoes[(nome_modelo, nome)] = p
            linhas.append(metrics_row(f"{nome_modelo}: {nome}", p.labels, p.predicted, p.losses))
    limiar, rotulos, previstos = length_rule(splits, bpe)
    linhas.append(metrics_row(f"regra do comprimento (> {limiar} tokens): teste", rotulos, previstos))
    report.table(METRICS_HEADERS, linhas)
    report.write(
        f"A última linha é uma linha de base sem modelo nenhum: spam é toda mensagem "
        f"com mais de {limiar} tokens, o limiar que mais acerta no treino. No treino, "
        "as spam têm em média o dobro de tokens das ham. É o patamar que o "
        "classificador precisa superar para mostrar que lê o conteúdo, e não só o tamanho."
    )
    report.write()

    report.write("**Matriz de confusão do teste** (linha = classe verdadeira, coluna = prevista):")
    report.write()
    for nome_modelo in ("antes", "depois"):
        p = previsoes[(nome_modelo, "teste")]
        (vn, fp), (fn, vp) = confusion_matrix(p.labels, p.predicted).tolist()
        report.table(
            [nome_modelo, "previsto not spam", "previsto spam"],
            [["de fato not spam", str(vn), str(fp)], ["de fato spam", str(fn), str(vp)]],
        )
    p = previsoes[("antes", "teste")]
    report.write(
        f"Antes do ajuste, o modelo chama de spam {int(p.predicted.sum())} das "
        f"{len(p.predicted)} mensagens de teste: a cabeça sorteada tem um viés "
        "que não depende da mensagem, e a acurácia fica no patamar do chute."
    )
    report.write()
    return previsoes


def experiment_a2(report: Report, previsoes) -> None:
    report.write("## A2 - Confiança e calibração")
    report.write()
    report.write(
        "**Pergunta:** além de acertar, o modelo sabe quando está em dúvida? "
        "Probabilidade de spam (softmax dos 2 logits da última posição) de cada "
        "mensagem de teste."
    )
    report.write()

    figura, eixo = new_axes(7.0, 3.6)
    bordas = [i / 20 for i in range(21)]
    linhas_hist = []
    for cor, nome_modelo in zip(SERIES_COLORS, ("antes", "depois")):
        p = previsoes[(nome_modelo, "teste")]
        prob_spam = p.probabilities[:, 1]
        contagem = torch.histc(prob_spam, bins=20, min=0.0, max=1.0)
        eixo.stairs(contagem.tolist(), bordas, color=cor, linewidth=1.6, label=nome_modelo)
        linhas_hist.append([nome_modelo] + [str(int(c)) for c in contagem.view(5, 4).sum(dim=1)])
    eixo.set_xlabel("probabilidade de spam")
    eixo.set_ylabel("mensagens de teste")
    eixo.set_title("Distribuição da probabilidade de spam no teste", fontsize=10)
    legend(eixo, loc="upper center")
    report.figure(save_figure(figura, "avaliacao-confianca.png"), "Probabilidade de spam no teste, antes e depois")
    report.table(
        ["modelo", "p < 0,2", "0,2 a 0,4", "0,4 a 0,6", "0,6 a 0,8", "p ≥ 0,8"],
        linhas_hist,
    )

    p = previsoes[("depois", "teste")]
    confianca = p.probabilities.max(dim=-1).values
    acertou = p.predicted == p.labels
    linhas = []
    for inicio, fim in zip(CONFIDENCE_BINS, CONFIDENCE_BINS[1:]):
        faixa = (confianca >= inicio) & (confianca < fim)
        n = int(faixa.sum())
        linhas.append(
            [
                f"{inicio:.2f} a {min(fim, 1.0):.2f}",
                str(n),
                pct(acertou[faixa].float().mean().item()) if n else "-",
                pct(confianca[faixa].mean().item()) if n else "-",
            ]
        )
    report.write("**Calibração do classificador ajustado** (confiança = probabilidade da classe escolhida):")
    report.write()
    report.table(["confiança", "mensagens", "acerto", "confiança média"], linhas)


def experiment_a3(report: Report, previsoes, splits) -> None:
    report.write("## A3 - Os erros do teste")
    report.write()
    p = previsoes[("depois", "teste")]
    erros = (p.predicted != p.labels).nonzero().flatten().tolist()
    linhas = []
    for i in sorted(erros, key=lambda j: -p.probabilities[j].max().item()):
        exemplo = splits.test[i]
        linhas.append(
            [
                CLASS_NAMES[exemplo.label],
                CLASS_NAMES[int(p.predicted[i])],
                f"{p.probabilities[i, 1].item():.3f}",
                f"`{compact(exemplo.text, 140)}`",
            ]
        )
    report.write(f"{len(erros)} erros em {len(p.labels)} mensagens, do mais confiante ao menos:")
    report.write()
    report.table(["verdadeira", "prevista", "p(spam)", "mensagem"], linhas)


def experiment_a4(report: Report, depois, previsoes, splits, bpe, max_length: int) -> None:
    report.write("## A4 - Fora do conjunto balanceado: as ham descartadas e a proporção real")
    report.write()
    report.write(
        f"**Pergunta:** o teste tem metade spam; o mundo, não. As "
        f"{thousands(len(splits.unused_ham))} mensagens ham que o balanceamento "
        "descartou não estão em nenhum dos três conjuntos: quantas o classificador "
        "marca como spam? E que precisão ele teria com 13,4% de spam, a proporção "
        "do conjunto original?"
    )
    report.write()
    inicio = time.perf_counter()
    p = predict(depois, examples_loader(splits.unused_ham, bpe, max_length))
    segundos = time.perf_counter() - inicio
    falsos = int(p.predicted.sum())
    taxa_fp = falsos / len(p.predicted)
    cortadas = ClassificationDataset(splits.unused_ham, bpe, max_length).truncated

    teste = previsoes[("depois", "teste")]
    m = binary_metrics(teste.labels, teste.predicted)
    revocacao = m.recall
    precisao_real = revocacao * REAL_SPAM_RATE / (revocacao * REAL_SPAM_RATE + taxa_fp * (1 - REAL_SPAM_RATE))

    # Conjunto simulado: os spam do teste e ham descartadas na proporção real.
    spam_teste = int(teste.labels.sum())
    n_ham = round(spam_teste * (1 - REAL_SPAM_RATE) / REAL_SPAM_RATE)
    sorteio = random.Random(42).sample(range(len(p.predicted)), n_ham)
    fp_simulado = int(p.predicted[sorteio].sum())
    vp_simulado = int(((teste.labels == 1) & (teste.predicted == 1)).sum())
    precisao_simulada = vp_simulado / (vp_simulado + fp_simulado)

    report.table(
        ["grandeza", "valor"],
        [
            ["ham descartadas avaliadas", thousands(len(p.predicted))],
            ["marcadas como spam (falsos positivos)", f"{falsos} ({pct(taxa_fp)})"],
            ["especificidade nas ham descartadas", pct(1 - taxa_fp)],
            ["especificidade no teste balanceado", pct(m.specificity)],
            ["mensagens cortadas em 120 tokens", str(cortadas)],
            ["revocação de spam no teste", pct(revocacao)],
            ["precisão no teste balanceado (50% spam)", pct(m.precision)],
            ["precisão esperada com 13,4% de spam (Bayes)", pct(precisao_real)],
            [f"precisão simulada: {spam_teste} spam do teste + {n_ham} ham descartadas", f"{pct(precisao_simulada)} ({fp_simulado} falsos positivos)"],
            ["tempo para classificar as ham descartadas", f"{segundos:.0f} s ({1000 * segundos / len(p.predicted):.0f} ms por mensagem)"],
        ],
    )
    report.write(
        "A precisão esperada vem de P(spam | marcado) = R·π / (R·π + FPR·(1−π)), "
        "com R a revocação do teste, FPR a taxa de falso positivo nas ham "
        "descartadas e π = 13,4%."
    )
    report.write()

    if falsos:
        indices = p.probabilities[:, 1].argsort(descending=True)[: min(falsos, 8)].tolist()
        report.write("Os falsos positivos mais confiantes:")
        report.write()
        report.table(
            ["p(spam)", "mensagem"],
            [[f"{p.probabilities[i, 1].item():.3f}", f"`{compact(splits.unused_ham[i].text, 140)}`"] for i in indices],
        )


def experiment_a5(report: Report, depois, splits, bpe, max_length: int) -> None:
    report.write("## A5 - O padding na hora de classificar")
    report.write()
    report.write(
        f"**Pergunta:** o modelo foi treinado lendo a posição {max_length - 1}, "
        f"depois de completar cada mensagem até {max_length} tokens. O que acontece "
        "se a mesma mensagem chegar com outro padding -- ou sem padding, lida no "
        "próprio último token?"
    )
    report.write()
    linhas = []
    resultados = []

    inicio = time.perf_counter()
    acertos = 0
    depois.eval()
    with torch.no_grad():
        for exemplo in splits.test:
            ids = torch.tensor(bpe.encode(exemplo.text)[: depois.context_length]).unsqueeze(0)
            acertos += int(depois(ids)[0, -1].argmax()) == exemplo.label
    resultados.append(("sem padding (último token da mensagem)", acertos / len(splits.test), time.perf_counter() - inicio))

    for comprimento in PADDING_LENGTHS:
        inicio = time.perf_counter()
        p = predict(depois, examples_loader(splits.test, bpe, comprimento))
        rotulo = f"padding até {comprimento}" + (" (o do treino)" if comprimento == max_length else "")
        resultados.append((rotulo, (p.predicted == p.labels).float().mean().item(), time.perf_counter() - inicio))

    for rotulo, acuracia, segundos in resultados:
        linhas.append([rotulo, pct(acuracia), f"{segundos:.0f} s"])
    report.table(["entrada", "acurácia de teste", "tempo (300 mensagens)"], linhas)


def experiment_a6(report: Report, antes, depois, bpe, max_length: int) -> None:
    report.write("## A6 - Mensagens novas")
    report.write()
    report.write(
        "Mensagens escritas para este teste, fora do conjunto de dados: as duas "
        "do livro, golpes comuns hoje (entrega, banco), mensagens legítimas com "
        "palavras típicas de spam (\"free\", \"urgent\", \"call\") e duas em "
        "português, língua que o GPT-2 quase não viu."
    )
    report.write()
    linhas = []
    acertos = 0
    for texto, esperado in NEW_MESSAGES:
        classe_antes, conf_antes = classify_text(antes, bpe, texto, max_length)
        classe, confianca = classify_text(depois, bpe, texto, max_length)
        acertos += classe == esperado
        linhas.append(
            [
                f"`{compact(texto)}`",
                esperado,
                f"{classe_antes} ({pct(conf_antes, 0)})",
                f"{classe} ({pct(confianca, 1)})",
                "sim" if classe == esperado else "**não**",
            ]
        )
    report.table(["mensagem", "esperado", "antes (confiança)", "depois (confiança)", "acertou"], linhas)
    report.write(f"Acertos depois do fine-tuning: {acertos} de {len(NEW_MESSAGES)}.")
    report.write()


def experiment_a7(report: Report, previsoes, splits, bpe) -> None:
    report.write("## A7 - Conteúdo ou comprimento?")
    report.write()
    limiar, _, _ = length_rule(splits, bpe)
    report.write(
        f"**Pergunta:** a regra \"spam se tiver mais de {limiar} tokens\" acerta "
        "83% do teste sem ler nada (A1). O classificador lê o conteúdo, ou "
        "aprendeu sobretudo o tamanho? O teste dividido pelos dois critérios: "
        "nos grupos \"spam curta\" e \"ham longa\", o comprimento aponta a "
        "classe errada."
    )
    report.write()
    p = previsoes[("depois", "teste")]
    tamanhos = torch.tensor([len(bpe.encode(e.text)) for e in splits.test])
    longa = tamanhos > limiar
    acertou = p.predicted == p.labels
    linhas = []
    for nome, rotulo, eh_longa, regra_acerta in (
        ("ham curta", 0, False, True),
        ("spam longa", 1, True, True),
        ("ham longa", 0, True, False),
        ("spam curta", 1, False, False),
    ):
        grupo = (p.labels == rotulo) & (longa == eh_longa)
        n = int(grupo.sum())
        linhas.append(
            [
                nome,
                str(n),
                "acerta" if regra_acerta else "erra",
                pct(acertou[grupo].float().mean().item()) if n else "-",
                f"{p.probabilities[grupo, 1].mean().item():.3f}" if n else "-",
            ]
        )
    report.table(["grupo do teste", "mensagens", "a regra do comprimento", "acurácia do classificador", "p(spam) média"], linhas)

    faixas = ((0, 10), (11, 20), (21, 31), (32, 45), (46, 120))
    linhas = []
    for inicio, fim in faixas:
        grupo = (tamanhos >= inicio) & (tamanhos <= fim)
        n = int(grupo.sum())
        spam = int(p.labels[grupo].sum())
        linhas.append(
            [
                f"{inicio} a {fim}",
                str(n),
                str(spam),
                pct(acertou[grupo].float().mean().item()) if n else "-",
            ]
        )
    report.write("Acurácia do classificador por tamanho da mensagem (tokens), no teste:")
    report.write()
    report.table(["tokens", "mensagens", "das quais spam", "acurácia"], linhas)


def experiment_a8(report: Report, previsoes, splits, bpe) -> None:
    report.write("## A8 - Mensagens repetidas: o que o teste realmente mede")
    report.write()
    linhas_arquivo = load_sms_spam()
    distintas = len({texto for _, texto in linhas_arquivo})
    treino = {e.text for e in splits.train}
    report.write(
        f"**Pergunta:** o arquivo tem {thousands(len(linhas_arquivo))} mensagens, mas só "
        f"{thousands(distintas)} distintas: spam em massa chega muitas vezes com o mesmo "
        "texto. Uma mensagem de teste idêntica a uma do treino não é um dado que o "
        "treino não viu. Quantas são, e quanto valem as métricas sem elas?"
    )
    report.write()
    limiar, _, _ = length_rule(splits, bpe)
    linhas = []
    for nome, exemplos, chave in (("validação", splits.validation, "validação"), ("teste", splits.test, "teste")):
        p = previsoes[("depois", chave)]
        repetida = torch.tensor([e.text in treino for e in exemplos])
        for grupo, mascara in (("todas", torch.ones_like(repetida)), ("repetidas do treino", repetida), ("inéditas", ~repetida)):
            n = int(mascara.sum())
            if n == 0:
                continue
            m = binary_metrics(p.labels[mascara], p.predicted[mascara])
            acertos = m.true_positives + m.true_negatives
            baixo, alto = wilson_interval(acertos, n)
            regra = torch.tensor([int(len(bpe.encode(e.text)) > limiar) for e in exemplos])[mascara]
            regra_acc = (regra == p.labels[mascara]).float().mean().item()
            linhas.append(
                [
                    f"{nome}: {grupo}",
                    str(n),
                    str(int(p.labels[mascara].sum())),
                    pct(m.accuracy),
                    f"{pct(baixo, 1)} a {pct(alto, 1)}",
                    f"{m.f1:.3f}" if not math.isnan(m.f1) else "indefinido",
                    pct(regra_acc),
                ]
            )
    report.table(
        ["conjunto", "mensagens", "spam", "acurácia", "IC 95%", "F1", "regra do comprimento"],
        linhas,
    )


def main() -> None:
    utf8_console()
    report = Report(RESULTS_PATH)
    inicio = time.perf_counter()
    bpe = BPETokenizer()

    report.write("# Sprint 6 - Avaliação do classificador de spam (Entregável 4)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/avaliacao_experimentos.py`. Não editar à mão: rode o script novamente."
    )
    report.write()

    splits = prepare_spam_splits()
    torch.manual_seed(BOOK_CLASSIFICATION_CONFIG.seed)
    loaders = create_classification_loaders(splits, bpe)
    salvo = book_classifier()
    depois = salvo.model
    antes = build_classifier(BOOK_CLASSIFICATION_CONFIG, DEVICE).eval()

    report.write(
        f"Classificador avaliado: o do livro (`BOOK_CLASSIFICATION_CONFIG`), "
        f"padding até {salvo.max_length} tokens, treinado em "
        f"{salvo.extra.get('seconds', float('nan')) / 60:.1f} min. Divisão: "
        f"{len(splits.train)} mensagens de treino, {len(splits.validation)} de "
        f"validação, {len(splits.test)} de teste e {thousands(len(splits.unused_ham))} "
        "ham fora do balanceamento. Acurácia de treino sobre os 130 lotes "
        "completos (1 040 mensagens), como no livro."
    )
    report.write()

    previsoes = experiment_a1(report, antes, depois, loaders, splits, bpe)
    experiment_a2(report, previsoes)
    experiment_a3(report, previsoes, splits)
    experiment_a4(report, depois, previsoes, splits, bpe, salvo.max_length)
    experiment_a5(report, depois, splits, bpe, salvo.max_length)
    experiment_a6(report, antes, depois, bpe, salvo.max_length)
    experiment_a7(report, previsoes, splits, bpe)
    experiment_a8(report, previsoes, splits, bpe)

    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    report.save()


if __name__ == "__main__":
    main()
