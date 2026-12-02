"""Avaliação das respostas do fine-tuning por instruções (Entregável 5, seção 7.8).

I3  Métricas locais das 110 respostas do teste, para o modelo do livro e o com
    a máscara da instrução: acerto exato, precisão, revocação e F1 de palavras,
    ROUGE-L, quantas pararam no <|endoftext|>, tamanho. A comparação par a
    par dos dois modelos, a distribuição do F1, os piores casos, e as três
    respostas do livro medidas com as mesmas métricas, ao lado das notas que o
    Llama 3 deu a elas -- a calibração do que as métricas veem e do que não veem.
I4  O juiz do livro (outro LLM, pelo Ollama), se ele estiver rodando nesta
    máquina. Se não estiver, o relatório diz isso e nada é inventado.

Lê só os JSON de resultados/ (respostas-livro.json, de livro_instrucoes.py, e
respostas-mascara.json, de instrucao_experimentos.py): roda em segundos, sem
modelo na memória, e pode ser refeito a qualquer momento.

Uso:
    python experimentos/sprint06/avaliacao_instrucoes.py
    python experimentos/sprint06/avaliacao_instrucoes.py --juiz phi3   # outro modelo do Ollama
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comum  # noqa: E402
from comum import (  # noqa: E402
    BOOK_RESPONSES_NAME,
    MASKED_RESPONSES_NAME,
    SERIES_COLORS,
    Report,
    compact,
    legend,
    new_axes,
    pct,
    save_figure,
    utf8_console,
)
from src.instruction import (  # noqa: E402
    JUDGE_MODEL,
    OLLAMA_URL,
    judge_responses,
    load_responses,
    ollama_available,
    ollama_models,
    score_response,
    score_responses,
)
from tests import book_reference as livro  # noqa: E402

SEED = 42
BOOTSTRAP_SAMPLES = 10_000
WORST_CASES = 8
F1_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def paired_bootstrap(diffs: list[float], samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> tuple[float, float]:
    """Intervalo de 95% da média das diferenças, reamostrando as entradas (com reposição).

    As duas listas de respostas são sobre as mesmas 110 entradas; reamostrar as
    diferenças por entrada, e não cada modelo à parte, desconta o que é
    dificuldade da entrada e deixa só o que é diferença entre os modelos.
    """
    gerador = random.Random(seed)
    n = len(diffs)
    medias = sorted(sum(diffs[gerador.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return medias[int(0.025 * samples)], medias[int(0.975 * samples) - 1]


def f1_histogram(scores) -> list[int]:
    """Quantas respostas em cada faixa de F1: [0; 0,2), ..., [0,8; 1), e exatamente 1."""
    contagens = [0] * len(F1_BINS)
    for s in scores:
        if s.f1 >= 1.0:
            contagens[-1] += 1
        else:
            contagens[min(int(s.f1 / 0.2), len(F1_BINS) - 2)] += 1
    return contagens


def experiment_i3(report: Report, modelos: dict[str, list[dict]]) -> dict:
    """I3: métricas locais."""
    report.write("## I3 - Métricas locais das respostas do teste")
    report.write()
    report.write(
        "**Pergunta:** quão perto as respostas geradas estão das respostas do dataset, medido "
        "sem nenhum outro modelo? E a máscara da instrução muda isso?"
    )
    report.write()
    report.write(
        "**Configuração:** cada resposta contra a do dataset, depois de normalizar (minúsculas, "
        "sem pontuação, sem artigos -- a normalização do SQuAD). Acerto exato: as duas iguais. "
        "Revocação: fração das palavras da referência presentes na resposta. Precisão: fração das "
        "palavras da resposta presentes na referência. F1: média harmônica das duas. ROUGE-L: a "
        "mesma conta sobre a maior subsequência comum, que respeita a ordem. Todas de 0 a 1, médias "
        "sobre as respostas. Implementação: `src/instruction/evaluation.py`."
    )
    report.write()

    notas = {}
    linhas = []
    for nome, respostas in modelos.items():
        por_resposta, resumo = score_responses(respostas)
        notas[nome] = por_resposta
        contem = sum(s.recall == 1.0 for s in por_resposta)
        linhas.append(
            [nome, str(resumo.count), pct(resumo.exact_match, 1), f"{resumo.precision:.3f}", f"{resumo.recall:.3f}",
             f"{resumo.f1:.3f}", f"{resumo.rouge_l:.3f}", f"{contem} ({pct(contem / resumo.count, 0)})",
             pct(resumo.stopped, 0), f"{resumo.mean_words:.1f} / {resumo.mean_reference_words:.1f}"]
        )
    report.table(
        ["modelo", "respostas", "acerto exato", "precisão", "revocação", "F1", "ROUGE-L",
         "contém a referência inteira", "pararam no eos", "palavras (resposta / referência)"],
        linhas,
    )

    nomes = list(modelos)
    if len(nomes) == 2:
        a, b = nomes
        diffs = [nb.f1 - na.f1 for na, nb in zip(notas[a], notas[b])]
        melhor = sum(d > 0 for d in diffs)
        pior = sum(d < 0 for d in diffs)
        baixo, alto = paired_bootstrap(diffs)
        media = sum(diffs) / len(diffs)
        report.write(
            f"**Par a par, no F1** ({b} menos {a}, nas mesmas {len(diffs)} entradas): {b} é melhor "
            f"em {melhor}, pior em {pior} e empata em {len(diffs) - melhor - pior}. Diferença média "
            f"{media:+.3f}, intervalo de 95% por bootstrap pareado ({BOOTSTRAP_SAMPLES} reamostragens, "
            f"seed {SEED}): [{baixo:+.3f}; {alto:+.3f}]."
            + (" O intervalo contém o zero: com 110 entradas, a diferença não se distingue do acaso."
               if baixo <= 0 <= alto else " O intervalo não contém o zero.")
        )
        report.write()

    faixas = ["[0; 0,2)", "[0,2; 0,4)", "[0,4; 0,6)", "[0,6; 0,8)", "[0,8; 1)", "1 (exata nas palavras)"]
    histogramas = {nome: f1_histogram(s) for nome, s in notas.items()}
    report.write("**Distribuição do F1:**")
    report.write()
    report.table(["faixa de F1", *nomes], [[f, *(str(histogramas[n][i]) for n in nomes)] for i, f in enumerate(faixas)])
    figura, eixo = new_axes(7.0, 3.4)
    largura = 0.8 / len(nomes)
    for k, nome in enumerate(nomes):
        eixo.bar([i + (k - (len(nomes) - 1) / 2) * largura for i in range(len(faixas))], histogramas[nome],
                 width=largura, color=SERIES_COLORS[k], label=nome)
    eixo.set_xticks(range(len(faixas)), [f.replace(" (exata nas palavras)", "") for f in faixas])
    eixo.set_xlabel("F1 de palavras contra a resposta do dataset")
    eixo.set_ylabel("respostas")
    titulo = "Distribuição do F1 das respostas do teste"
    eixo.set_title(titulo, fontsize=10)
    legend(eixo, loc="upper left")
    report.figure(save_figure(figura, "instrucoes-f1.png"), titulo)
    report.write("Os valores da figura são os da tabela acima.")
    report.write()

    principal = nomes[0]
    respostas = modelos[principal]
    ordem = sorted(range(len(respostas)), key=lambda i: (notas[principal][i].f1, i))[:WORST_CASES]
    report.write(f"**As {WORST_CASES} respostas de menor F1 do {principal}:**")
    report.write()
    report.table(
        ["#", "instrução / input", "resposta do dataset", "resposta do modelo", "F1", "revocação"],
        [[str(i), compact(respostas[i]["instruction"] + (f" / {respostas[i]['input']}" if respostas[i]["input"] else ""), 70),
          compact(respostas[i]["output"], 70), compact(respostas[i]["model_response"], 90),
          f"{notas[principal][i].f1:.2f}", f"{notas[principal][i].recall:.2f}"] for i in ordem],
    )

    report.write(
        "**Calibração com o livro:** as três respostas que o livro imprime (p. 235-236), "
        "medidas com as métricas daqui, ao lado da nota que o Llama 3 deu a cada uma (p. 244-245):"
    )
    report.write()
    linhas = []
    calibracao = []
    for i, (resposta, nota_juiz) in enumerate(zip(livro.IT_TEST_RESPONSES, livro.JUDGE_EXAMPLE_SCORES)):
        referencia = respostas[i]["output"]
        s = score_response(resposta, referencia)
        calibracao.append(s)
        linhas.append([compact(referencia), compact(resposta), "sim" if s.exact else "não",
                       f"{s.recall:.2f}", f"{s.f1:.2f}", f"{s.rouge_l:.2f}", str(nota_juiz)])
    report.table(["resposta do dataset", "resposta do livro", "exata", "revocação", "F1", "ROUGE-L", "nota do Llama 3"], linhas)
    if len(calibracao) == 3:
        carro, nuvem, austen = calibracao
        report.write(
            f"A resposta da nuvem está errada (cumulus no lugar de cumulonimbus) e tem F1 "
            f"{nuvem.f1:.2f}, perto do da resposta do carro ({carro.f1:.2f}), que está certa: as duas "
            "repetem quase toda a frase da referência, e o que decide é uma palavra só. A do Jane "
            f"Austen está certa e tem o menor F1 ({austen.f1:.2f}), porque diz mais palavras do que a "
            f"referência; a revocação ({austen.recall:.2f}) a reconhece, mas também dá "
            f"{nuvem.recall:.2f} à da nuvem. O juiz por LLM separa as três "
            f"({', '.join(str(n) for n in livro.JUDGE_EXAMPLE_SCORES)}); as métricas de palavras, "
            "não. Os números de I3 medem semelhança de palavras com a referência, não correção."
        )
        report.write()
    return notas


def experiment_i4(report: Report, modelos: dict[str, list[dict]], notas: dict, juiz: str, url: str) -> None:
    """I4: o juiz do livro, se houver Ollama."""
    report.write("## I4 - O juiz do livro (outro LLM, pelo Ollama)")
    report.write()
    report.write(
        f"**Configuração:** o prompt da listing 7.11 (nota inteira de 0 a 100, com a resposta do "
        f"dataset como referência), mandado ao modelo `{juiz}` do Ollama em `{url}`, com seed 123, "
        "temperatura 0 e contexto de 2 048 tokens. O livro usa o Llama 3 de 8 B e obtém média "
        f"{livro.JUDGE_AVERAGE_SCORE} para o modelo dele (p. 246); a nota de outro juiz não é comparável a essa."
    )
    report.write()

    if not ollama_available(url):
        report.write(
            f"**Não executado:** o Ollama não respondeu em `{url}`. Nesta máquina ele não está "
            "instalado: o Llama 3 de 8 B pede ~16 GB de RAM, e ela tem 15 GB. Para rodar onde houver "
            "Ollama: `ollama pull llama3` (ou `phi3`, ~8 GB) e `python "
            "experimentos/sprint06/avaliacao_instrucoes.py --juiz llama3`."
        )
        report.write()
        return
    disponiveis = ollama_models(url)
    if not any(m == juiz or m.startswith(f"{juiz}:") for m in disponiveis):
        report.write(f"**Não executado:** o Ollama está no ar, mas sem o modelo `{juiz}` (tem: {disponiveis}).")
        report.write()
        return

    linhas = []
    for nome, respostas in modelos.items():
        inicio = time.perf_counter()
        resultado = judge_responses(respostas, model=juiz)
        segundos = time.perf_counter() - inicio
        validas = [(n, s.f1) for n, s in zip(resultado.scores, notas[nome]) if n is not None]
        correlacao = pearson([n for n, _ in validas], [f for _, f in validas])
        linhas.append([nome, f"{len(resultado.valid)} de {len(respostas)}", f"{resultado.mean:.2f}",
                       f"{correlacao:.2f}", f"{segundos / 60:.1f} min"])
    report.table(["modelo", "notas válidas", "nota média (0-100)", "correlação com o F1", "tempo"], linhas)


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--juiz", default=JUDGE_MODEL, help=f"modelo do Ollama que dá as notas (padrão: {JUDGE_MODEL})")
    parser.add_argument("--ollama", default=OLLAMA_URL, help=f"endereço do Ollama (padrão: {OLLAMA_URL})")
    parser.add_argument("--resultados", type=Path, default=None, help="pasta dos JSON (padrão: resultados/)")
    args = parser.parse_args()
    utf8_console()
    if args.resultados is not None:
        comum.RESULTS_DIR = args.resultados
        comum.FIGURES_DIR = args.resultados / "figuras"

    modelos = {}
    for nome, arquivo in (("modelo do livro", BOOK_RESPONSES_NAME), ("com máscara", MASKED_RESPONSES_NAME)):
        caminho = comum.RESULTS_DIR / arquivo
        if caminho.exists():
            modelos[nome] = load_responses(caminho)
    if "modelo do livro" not in modelos:
        raise SystemExit(f"{BOOK_RESPONSES_NAME} não existe: rode antes livro_instrucoes.py.")

    report = Report(comum.RESULTS_DIR / "instrucoes-avaliacao.md")
    report.write("# Sprint 6 - Avaliação das respostas do fine-tuning por instruções (Entregável 5)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/avaliacao_instrucoes.py`. Não editar à mão: rode o script novamente."
    )
    report.write()
    report.write(
        "Fontes: `resultados/respostas-livro.json` (o modelo do livro, L14 de "
        "[`livro-instrucoes.md`](livro-instrucoes.md))"
        + (" e `resultados/respostas-mascara.json` (o modelo com a máscara da instrução, I2 de "
           "[`instrucoes.md`](instrucoes.md))." if "com máscara" in modelos
           else ". `respostas-mascara.json` ainda não existe: só o modelo do livro é avaliado.")
    )
    report.write()

    notas = experiment_i3(report, modelos)
    experiment_i4(report, modelos, notas, args.juiz, args.ollama)
    report.save()
    print(f"\nRelatório: {report.path}")


if __name__ == "__main__":
    main()
