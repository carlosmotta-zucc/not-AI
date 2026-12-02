"""Exemplos do livro reproduzidos com o código do projeto (capítulo 7).

A continuação de livro_exemplos.py (L1-L8, seção 5.5 e capítulo 6): cada
exemplo do capítulo 7 é refeito com src/ e o resultado vai ao lado do valor
impresso, com a página.

L9   7.2   O conjunto de dados: entradas, exemplos, formato Alpaca, divisão
L10  7.3   Lotes: o collate de brinquedo, o -100 na cross-entropy, o padding por lote nos dados reais
L11  7.4   Os DataLoaders: quantos lotes, e os shapes com seed 123
L12  7.5   O GPT-2 medium antes do ajuste: tamanho e a resposta que não segue a instrução
L13  7.6   O fine-tuning: perdas iniciais nas duas réguas, log, amostras de época, tempo, curvas
L14  7.7   As respostas do teste: as três impressas no livro, o arquivo com as 110

Uma ressalva que vale para a L13 e a L14: o livro rodou o capítulo 7 numa GPU
A100 (p. 230), e o projeto roda em CPU. As operações são as mesmas, mas a
ordem das somas dentro de cada multiplicação de matrizes não, e o float32
arredonda diferente. Os valores anteriores ao treino batem até a 5ª casa; o
log, onde cada diferença se acumula por 230 passos, é comparado na 3ª casa, e
o relatório publica o desvio de cada linha em vez de esconder as que não batem.

Custo: o fine-tuning leva cerca de uma hora em CPU e ~9 GB de RAM (os 406 M
de pesos do medium treinam todos); as 110 respostas, uns 25 minutos. O modelo
ajustado vai para checkpoints/sprint06-instrucoes-gpt2-medium.pth (não
versionado) e as respostas para resultados/respostas-livro.json (versionado).

Uso:
    python experimentos/sprint06/livro_instrucoes.py
    python experimentos/sprint06/livro_instrucoes.py --rapido   # GPT-2 small, poucos lotes: só confere que roda
"""

import argparse
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comum  # noqa: E402
from comum import (  # noqa: E402
    BOOK_RESPONSES_NAME,
    DEVICE,
    Checks,
    INK_SECONDARY,
    SERIES_COLORS,
    Report,
    compact,
    curves,
    free_memory,
    legend,
    new_axes,
    pct,
    same_text,
    save_figure,
    thousands,
    utf8_console,
    write_summary,
)
from src.generation import generate, text_to_token_ids, token_ids_to_text  # noqa: E402
from src.instruction import (  # noqa: E402
    BOOK_INSTRUCTION_CONFIG,
    IGNORE_INDEX,
    InstructionSplits,
    create_instruction_loaders,
    finetune_instruction,
    format_input,
    format_response,
    generate_test_responses,
    instruction_collate,
    instruction_loader_loss,
    load_instruction_data,
    save_instruction_model,
    save_responses,
    split_instruction_data,
)
from src.pretrained import load_pretrained_gpt2  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import loader_loss  # noqa: E402
from tests import book_reference as livro  # noqa: E402

LOSS_PRINT_TOLERANCE = 5e-4  # meia unidade na 3ª casa
CE_PRINT_TOLERANCE = 5e-5  # meia unidade na 4ª casa
# As perdas iniciais da p. 230 têm 16 algarismos, mas vieram de uma GPU.
GPU_CPU_TOLERANCE = 5e-5


def example_9_dataset(report: Report, checks: Checks, bpe: BPETokenizer) -> InstructionSplits:
    """L9: o conjunto de dados."""
    report.write("## L9 - Seção 7.2: o conjunto de dados (p. 207-210)")
    report.write()
    report.write(
        "**Exemplo do livro:** baixar o `instruction-data.json` (1 100 pares instrução / "
        "resposta), formatar duas entradas no estilo Alpaca e dividir em 85% / 10% / 5% "
        "sem embaralhar."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `load_instruction_data` (o mesmo arquivo, baixado de um "
        "commit fixo do repositório do livro e conferido pelo SHA-256), `format_input` e "
        "`format_response`, `split_instruction_data`."
    )
    report.write()

    dados = load_instruction_data()
    splits = split_instruction_data(dados)
    linhas = [
        ["entradas", str(livro.INSTRUCTION_ENTRIES), str(len(dados)),
         checks.add("7.2", "número de entradas", len(dados) == livro.INSTRUCTION_ENTRIES)],
    ]
    for indice, esperado in livro.INSTRUCTION_EXAMPLES.items():
        linhas.append(
            [f"`data[{indice}]`", compact(esperado["instruction"], 50), compact(dados[indice]["instruction"], 50),
             checks.add("7.2", f"data[{indice}]", dados[indice] == esperado)]
        )
        formatado = format_input(dados[indice]) + format_response(dados[indice])
        linhas.append(
            [f"`data[{indice}]` no formato Alpaca", "texto da p. 209-210", f"{len(formatado)} caracteres",
             checks.add("7.2", f"formato Alpaca de data[{indice}]", formatado == livro.ALPACA_FORMATTED[indice])]
        )
    for nome, esperado in livro.INSTRUCTION_SPLIT_SIZES.items():
        obtido = splits.sizes()[nome]
        linhas.append([f"tamanho de {nome}", str(esperado), str(obtido),
                       checks.add("7.2", f"tamanho de {nome}", obtido == esperado)])
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)

    sem_input = sum(1 for entrada in dados if not entrada["input"])
    comprimentos = [len(bpe.encode(format_input(e) + format_response(e))) for e in dados]
    respostas = [len(bpe.encode(format_response(e))) for e in dados]
    report.write(
        f"Além do livro: {sem_input} das {len(dados)} entradas ({pct(sem_input / len(dados), 0)}) "
        "têm o input vazio e saem sem a seção `### Input:`. Formatado e tokenizado, cada "
        f"texto tem de {min(comprimentos)} a {max(comprimentos)} tokens (média "
        f"{sum(comprimentos) / len(comprimentos):.1f}), dos quais a resposta (com o "
        f"cabeçalho `### Response:`) é {pct(sum(respostas) / sum(comprimentos), 0)} dos tokens: "
        "a maior parte de cada exemplo é o prompt, e só o preâmbulo e o cabeçalho "
        f"`### Instruction:`, iguais em todas as entradas, somam "
        f"{len(bpe.encode(format_input({'instruction': '', 'input': ''})))} tokens."
    )
    report.write()
    return splits


def example_10_batching(report: Report, checks: Checks, splits: InstructionSplits, bpe: BPETokenizer) -> None:
    """L10: o collate e o -100."""
    report.write("## L10 - Seção 7.3: lotes, padding e o -100 (p. 211-222)")
    report.write()
    report.write(
        "**Exemplo do livro:** o collate aplicado a três listas de tamanhos 5, 2 e 3; "
        "depois, três contas de cross-entropy mostrando que o alvo -100 não entra na perda."
    )
    report.write()
    report.write("**Como foi refeito:** `instruction_collate` e `F.cross_entropy`.")
    report.write()

    entradas, alvos = instruction_collate(list(livro.TOY_BATCH))
    _, rascunho = instruction_collate(list(livro.TOY_BATCH), ignore_index=50256)
    linhas = [
        ["entradas (p. 215)", str(livro.TOY_INPUTS), str(entradas.tolist()),
         checks.add("7.3", "entradas do lote de brinquedo", entradas.tolist() == livro.TOY_INPUTS)],
        ["alvos sem -100 (p. 218)", str(livro.TOY_TARGETS_DRAFT), str(rascunho.tolist()),
         checks.add("7.3", "alvos do rascunho", rascunho.tolist() == livro.TOY_TARGETS_DRAFT)],
        ["alvos com -100 (p. 221)", str(livro.TOY_TARGETS), str(alvos.tolist()),
         checks.add("7.3", "alvos com -100", alvos.tolist() == livro.TOY_TARGETS)],
    ]
    report.table(["tensor", "livro", "obtido", "confere"], linhas)

    perda_1 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_1), torch.tensor(livro.CE_TARGETS_1)).item()
    perda_2 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_2), torch.tensor(livro.CE_TARGETS_2)).item()
    perda_3 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_2), torch.tensor(livro.CE_TARGETS_3)).item()
    linhas = [
        ["2 alvos `[0, 1]`", f"{livro.CE_LOSS_1:.4f}", f"{perda_1:.4f}",
         checks.add("7.3", "cross-entropy de 2 alvos", abs(perda_1 - livro.CE_LOSS_1) < CE_PRINT_TOLERANCE)],
        ["3 alvos `[0, 1, 1]`", f"{livro.CE_LOSS_2:.4f}", f"{perda_2:.4f}",
         checks.add("7.3", "cross-entropy de 3 alvos", abs(perda_2 - livro.CE_LOSS_2) < CE_PRINT_TOLERANCE)],
        ["3 alvos `[0, 1, -100]`", f"igual à de 2 ({livro.CE_LOSS_1:.4f})", f"{perda_3:.4f}",
         checks.add("7.3", "-100 ignorado", perda_3 == perda_1)],
    ]
    report.table(["cross-entropy", "livro", "obtido", "confere"], linhas)

    # Nos dados reais: quanto do lote é conta útil, com padding por lote e com
    # padding global (tudo até a maior entrada do treino, como no capítulo 6).
    torch.manual_seed(livro.BOOK_SEED)
    loaders = create_instruction_loaders(splits, bpe)
    posicoes = validos = 0
    exemplos = 0
    for x, y in loaders.train:
        posicoes += y.numel()
        validos += int((y != IGNORE_INDEX).sum())
        exemplos += x.shape[0]
    maior = max(loaders.train.dataset.lengths)
    global_posicoes = exemplos * maior
    report.write(
        f"Nos dados do capítulo, numa época de treino ({exemplos} exemplos): o padding por "
        f"lote gera {thousands(posicoes)} posições, das quais {thousands(validos)} "
        f"({pct(validos / posicoes, 1)}) são alvos que contam -- o resto é padding "
        f"trocado por -100. Completar tudo até a maior entrada do treino ({maior} tokens), "
        f"como no capítulo 6, daria {thousands(global_posicoes)} posições, "
        f"{pct(global_posicoes / posicoes - 1, 0)} a mais de conta para os mesmos "
        "alvos válidos."
    )
    report.write()


def example_11_loaders(report: Report, checks: Checks, splits: InstructionSplits, bpe: BPETokenizer):
    """L11: os DataLoaders."""
    report.write("## L11 - Seção 7.4: os DataLoaders (p. 223-226)")
    report.write()
    report.write(
        "**Exemplo do livro:** loaders com lotes de 8, `allowed_max_length` 1 024, treino "
        "embaralhado sem o último lote incompleto; os shapes do loader de treino com seed 123."
    )
    report.write()
    report.write("**Como foi refeito:** `create_instruction_loaders`, com `torch.manual_seed(123)` antes.")
    report.write()

    torch.manual_seed(livro.BOOK_SEED)
    loaders = create_instruction_loaders(
        splits, bpe, livro.INSTRUCTION_BATCH_SIZE, livro.INSTRUCTION_ALLOWED_MAX_LENGTH
    )
    shapes = [tuple(x.shape) for x, _ in loaders.train]
    primeiros = shapes[: len(livro.FIRST_TRAIN_BATCH_SHAPES)]
    ultimos = shapes[-len(livro.LAST_TRAIN_BATCH_SHAPES):]
    linhas = [
        ["primeiros lotes (p. 225)", str(livro.FIRST_TRAIN_BATCH_SHAPES), str(primeiros),
         checks.add("7.4", "shapes dos primeiros lotes", primeiros == livro.FIRST_TRAIN_BATCH_SHAPES)],
        ["últimos lotes (p. 226)", str(livro.LAST_TRAIN_BATCH_SHAPES), str(ultimos),
         checks.add("7.4", "shapes dos últimos lotes", ultimos == livro.LAST_TRAIN_BATCH_SHAPES)],
    ]
    report.table(["lotes de treino", "livro", "obtido", "confere"], linhas)
    larguras = [t for _, t in shapes]
    report.write(
        f"Lotes por época: {len(loaders.train)} de treino, {len(loaders.validation)} de validação, "
        f"{len(loaders.test)} de teste. O comprimento T dos lotes de treino varia de "
        f"{min(larguras)} a {max(larguras)} tokens (média {sum(larguras) / len(larguras):.1f}): "
        "cada lote só é completado até a sua maior entrada."
    )
    report.write()
    return loaders


def example_12_before(report: Report, checks: Checks, splits: InstructionSplits, bpe: BPETokenizer, model_name: str):
    """L12: o medium antes do ajuste."""
    report.write("## L12 - Seção 7.5: o GPT-2 medium antes do ajuste (p. 226-229)")
    report.write()
    report.write(
        "**Exemplo do livro:** trocar o GPT-2 small pelo medium (355 M) -- o small tem "
        "capacidade de menos para seguir instruções (p. 226) -- e pedir a ele, ainda sem "
        "ajuste, a primeira instrução da validação, com 35 tokens gulosos."
    )
    report.write()
    report.write("**Como foi refeito:** `load_pretrained_gpt2(\"gpt2-medium\")` e o `generate()` da Sprint 4.")
    report.write()

    modelo = load_pretrained_gpt2(model_name, device=DEVICE)
    validacao_0 = splits.validation[0]
    prompt = format_input(validacao_0)
    torch.manual_seed(livro.BOOK_SEED)
    ids = generate(modelo, text_to_token_ids(prompt, bpe), livro.PRE_FT_NEW_TOKENS, eos_id=50256)
    resposta = token_ids_to_text(ids, bpe)[len(prompt):].strip()
    linhas = [
        ["instrução de `val_data[0]`", compact(livro.VAL_0_INSTRUCTION), compact(validacao_0["instruction"]),
         checks.add("7.5", "val_data[0]", validacao_0["instruction"] == livro.VAL_0_INSTRUCTION)],
        ["resposta antes do ajuste (p. 229)", compact(livro.PRE_FT_RESPONSE), compact(resposta),
         checks.add("7.5", "resposta antes do ajuste", same_text(resposta, livro.PRE_FT_RESPONSE))],
    ]
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)
    total = sum(p.numel() for p in modelo.parameters())
    report.write(
        f"O modelo tem {thousands(total)} parâmetros: os 355 M do GPT-2 medium mais a cópia "
        "da tabela de tokens na cabeça de saída (51 M), que a carga de pesos põe em "
        "`out_head` porque o `GPTModel` não amarra as duas (ver o doc 01). Antes do ajuste "
        "ele cria a seção `### Response:`, porque continua o padrão do texto, mas repete a "
        "frase original e emenda outra `### Instruction:`: completa texto, não segue pedido."
    )
    report.write()
    return modelo


def example_13_finetuning(report: Report, checks: Checks, modelo, loaders, splits, bpe: BPETokenizer, cfg, rapido: bool):
    """L13: perdas iniciais e o fine-tuning."""
    report.write("## L13 - Seção 7.6: o fine-tuning (p. 229-232)")
    report.write()
    report.write(
        f"**Exemplo do livro:** perdas iniciais sobre 5 lotes de cada conjunto, com seed 123; "
        f"depois, seed 123, AdamW com lr {cfg.learning_rate:g} e weight decay "
        f"{cfg.weight_decay} sobre todos os pesos, {cfg.num_epochs} épocas, avaliação a cada "
        f"{cfg.eval_freq} passos sobre {cfg.eval_iter} lotes, amostra gulosa de "
        f"{cfg.sample_tokens} tokens a partir de `format_input(val_data[0])` no fim de cada época."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `instruction_loader_loss` (a média simples das perdas dos "
        "lotes, o `calc_loss_loader` do livro) e `finetune_instruction`, que chama o "
        "`train_model` da Sprint 5 com `evaluator=evaluate_instruction`."
    )
    report.write()

    lotes = livro.INSTRUCTION_INITIAL_LOSS_BATCHES
    torch.manual_seed(livro.BOOK_SEED)
    iniciais = {
        "train": instruction_loader_loss(modelo, loaders.train, lotes),
        "validation": instruction_loader_loss(modelo, loaders.validation, lotes),
    }
    torch.manual_seed(livro.BOOK_SEED)  # os mesmos 5 lotes de treino
    ponderadas = {
        "train": loader_loss(modelo, loaders.train, lotes),
        "validation": loader_loss(modelo, loaders.validation, lotes),
    }
    linhas = []
    for nome, esperado in livro.INSTRUCTION_INITIAL_LOSSES.items():
        obtido = iniciais[nome]
        linhas.append(
            [f"perda inicial de {nome}", f"{esperado:.10f}", f"{obtido:.10f}", f"{obtido - esperado:+.1e}",
             f"{ponderadas[nome]:.4f}",
             checks.add("7.6", f"perda inicial de {nome}", abs(obtido - esperado) < GPU_CPU_TOLERANCE)]
        )
    report.table(
        ["grandeza", "livro (GPU)", "obtido (CPU, média do livro)", "diferença", "régua da Sprint 5", "confere"],
        linhas,
    )
    report.write(
        "A média do livro bate até a 5ª casa; a diferença é o arredondamento do float32 "
        "em outra máquina (a tolerância aqui é 5e-5). A coluna \"régua da Sprint 5\" é o "
        "`loader_loss`, que pondera cada lote por `numel()` -- contando as posições -100 e "
        "dando mais peso aos lotes longos: sobre os mesmos 5 lotes, erra já na 3ª casa. É "
        "por isso que o `train_model` recebeu o parâmetro `evaluator`."
    )
    report.write()

    run = finetune_instruction(cfg, loaders, bpe, format_input(splits.validation[0]), DEVICE, model=modelo)
    historico = run.history
    run = run._replace(optimizer=None)  # o estado do AdamW (3,2 GB) não é mais necessário
    free_memory()

    linhas = []
    desvios = []
    for i, passo in enumerate(historico.steps):
        referencia = livro.IT_TRAINING_LOG.get(passo)
        if referencia is None:
            coluna_livro, coluna_desvio, confere = "-", "-", "-"
        else:
            epoca, treino_livro, validacao_livro = referencia
            d_treino = historico.train_losses[i] - treino_livro
            d_validacao = historico.val_losses[i] - validacao_livro
            desvios.append((passo, d_treino, d_validacao))
            ok = (
                epoca == historico.epochs[i]
                and abs(d_treino) < LOSS_PRINT_TOLERANCE
                and abs(d_validacao) < LOSS_PRINT_TOLERANCE
            )
            coluna_livro = f"{treino_livro:.3f} / {validacao_livro:.3f}"
            coluna_desvio = f"{d_treino:+.3f} / {d_validacao:+.3f}"
            confere = checks.add("7.6", f"log do passo {passo}", ok)
        linhas.append(
            [str(historico.epochs[i]), f"{passo:06d}", thousands(historico.tokens_seen[i]),
             f"{historico.train_losses[i]:.3f}", f"{historico.val_losses[i]:.3f}",
             coluna_livro, coluna_desvio, confere]
        )
    report.write("**Log do treino** (o livro imprime só as linhas com valor na coluna dele):")
    report.write()
    report.table(
        ["época", "passo", "tokens vistos", "treino", "validação", "livro (treino / validação)",
         "diferença", "confere"],
        linhas,
    )
    if desvios:
        maior = max(desvios, key=lambda d: max(abs(d[1]), abs(d[2])))
        report.write(
            f"Maior diferença para o livro nas {len(desvios)} linhas impressas: "
            f"{max(abs(maior[1]), abs(maior[2])):.3f} no passo {maior[0]}."
        )
        report.write()

    linhas = []
    for epoca, esperado in livro.IT_EPOCH_SAMPLES.items():
        obtido = historico.samples[epoca - 1] if epoca <= len(historico.samples) else ""
        linhas.append(
            [str(epoca), compact(esperado, 90), compact(obtido, 90),
             checks.add("7.6", f"amostra da época {epoca}", same_text(obtido, esperado))]
        )
    report.write(
        "**Amostras do fim de cada época** (50 tokens gulosos a partir do prompt de "
        "`val_data[0]`; mostradas a partir de `### Response:`):"
    )
    report.write()
    corte = "### Response:"
    report.table(
        ["época", "livro (p. 232)", "obtido", "confere"],
        [[e, l[l.find(corte):] if corte in l else l, o[o.find(corte):] if corte in o else o, c] for e, l, o, c in linhas],
    )

    report.write(
        f"Tempo: {run.seconds / 60:.1f} min em CPU "
        f"({', '.join(f'{s / 60:.1f}' for s in historico.epoch_seconds)} min por época, dos quais "
        f"{sum(historico.monitor_seconds) / 60:.1f} min em avaliação e amostras). O livro cita "
        f"{livro.IT_MINUTES_A100} min numa A100 e {livro.IT_MINUTES_M3_CPU} min na CPU de um MacBook Air M3."
    )
    report.write()

    figura, eixo = new_axes(7.0, 3.6)
    curves(eixo, historico, len(loaders.train), SERIES_COLORS[0], kind="loss")
    eixo.set_ylim(bottom=0)
    topo = eixo.twiny()
    topo.plot(historico.tokens_seen, historico.train_losses, alpha=0)
    topo.set_xlabel("tokens vistos", color=INK_SECONDARY)
    topo.tick_params(colors=INK_SECONDARY, labelsize=9)
    for lado in ("top", "right"):
        topo.spines[lado].set_visible(False)
    titulo = "Perdas de treino e validação no fine-tuning por instruções (figura 7.17 do livro)"
    eixo.set_title(titulo, fontsize=10)
    legend(eixo, loc="best")
    report.figure(save_figure(figura, "livro-instrucoes-perdas.png"), titulo)
    report.write("Os valores da figura são os do log acima.")
    report.write()

    caminho = save_instruction_model(
        comum.INSTRUCTION_MODEL_PATH, run.model, cfg, historico, extra={"seconds": run.seconds}
    )
    report.write(
        f"O modelo ajustado foi gravado em `checkpoints/{caminho.name}` (fora do controle "
        "de versão), de onde `instrucao_experimentos.py` e `demo.py` o leem."
        if not rapido else f"(--rapido: modelo gravado em {caminho}.)"
    )
    report.write()
    return run.model


def example_14_responses(report: Report, checks: Checks, modelo, splits, bpe: BPETokenizer, cfg) -> None:
    """L14: as respostas do teste."""
    report.write("## L14 - Seção 7.7: as respostas do teste (p. 233-238)")
    report.write()
    report.write(
        f"**Exemplo do livro:** gerar a resposta de cada uma das {len(splits.test)} entradas "
        f"de teste (gulosa, até {cfg.response_tokens} tokens, parando no `<|endoftext|>`), "
        "tirar o prompt e o cabeçalho `### Response:` e gravar tudo em JSON."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `generate_test_responses` e `save_responses`. A extração "
        "corta no primeiro `<|endoftext|>` antes de decodificar: o `generate` do projeto "
        "anexa o marcador antes de parar, e o do livro não."
    )
    report.write()

    inicio = time.perf_counter()
    respostas = generate_test_responses(modelo, bpe, splits.test, cfg.response_tokens, log=print)
    segundos = time.perf_counter() - inicio
    caminho = save_responses(comum.RESULTS_DIR / BOOK_RESPONSES_NAME, respostas)

    linhas = []
    for i, esperado in enumerate(livro.IT_TEST_RESPONSES[: len(respostas)]):
        obtido = respostas[i]["model_response"]
        linhas.append(
            [compact(splits.test[i]["instruction"], 60), compact(splits.test[i]["output"], 60),
             compact(esperado), compact(obtido),
             checks.add("7.7", f"resposta de test_data[{i}]", obtido == esperado)]
        )
    report.table(["instrução", "resposta do dataset", "livro (p. 235-236)", "obtido", "confere"], linhas)

    pararam = sum(r["model_response_stopped"] for r in respostas)
    tokens = [r["model_response_tokens"] for r in respostas]
    report.write(
        f"As {len(respostas)} respostas levaram {segundos / 60:.1f} min "
        f"({segundos / len(respostas):.1f} s cada; o livro cita 1 min numa A100 e 6 min num M3). "
        f"{pararam} de {len(respostas)} terminaram sozinhas no `<|endoftext|>`; as respostas "
        f"têm de {min(tokens)} a {max(tokens)} tokens (média {sum(tokens) / len(tokens):.1f}). "
        f"Gravadas em `resultados/{caminho.name}`, de onde `avaliacao_instrucoes.py` calcula as métricas."
    )
    report.write()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true",
                        help="GPT-2 small e poucos lotes; resultados numa pasta temporária")
    args = parser.parse_args()
    utf8_console()

    cfg = BOOK_INSTRUCTION_CONFIG
    if args.rapido:
        comum.RESULTS_DIR = Path(tempfile.mkdtemp())
        comum.FIGURES_DIR = comum.RESULTS_DIR / "figuras"
        comum.INSTRUCTION_MODEL_PATH = comum.RESULTS_DIR / "modelo.pth"
        cfg = replace(cfg, model_name="gpt2-small", num_epochs=1, eval_freq=1, eval_iter=2,
                      sample_tokens=10, response_tokens=20)

    report = Report(comum.RESULTS_DIR / "livro-instrucoes.md")
    checks = Checks()
    bpe = BPETokenizer()
    inicio = time.perf_counter()

    report.write("# Sprint 6 - Exemplos do livro reproduzidos (capítulo 7)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/livro_instrucoes.py`. Não editar à mão: rode o script novamente."
    )
    report.write()
    report.write(
        "Continuação de [`livro.md`](livro.md) (L1-L8). Cada exemplo foi refeito com o código "
        "de `src/`, com a seed do livro (123) e em CPU, e comparado com o valor impresso. "
        "Contagens, Token IDs e textos conferem com igualdade exata (textos com o espaço em "
        "branco normalizado, porque o livro os imprime quebrados em linhas); perdas do log, "
        "na 3ª casa. O livro gerou o log e as respostas numa GPU A100 (p. 230); ver a L13. "
        "Fonte dos valores do livro: `tests/book_reference.py`."
    )
    report.write()
    if args.rapido:
        report.write(f"**--rapido:** `{cfg.model_name}`, 1 época sobre 24 entradas, 3 respostas. "
                     "As comparações com o livro não valem nesta execução.")
        report.write()
    resumo = report.mark()

    splits = example_9_dataset(report, checks, bpe)
    if args.rapido:
        splits = InstructionSplits(splits.train[:24], splits.validation[:16], splits.test[:3])
    example_10_batching(report, checks, splits, bpe)
    loaders = example_11_loaders(report, checks, splits, bpe)
    modelo = example_12_before(report, checks, splits, bpe, cfg.model_name)
    modelo = example_13_finetuning(report, checks, modelo, loaders, splits, bpe, cfg, args.rapido)
    example_14_responses(report, checks, modelo, splits, bpe, cfg)

    report.write(f"Configuração: `{asdict(cfg)}`.")
    report.write()
    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    write_summary(report, checks, resumo)
    report.save()
    print(f"\nRelatório: {report.path}")


if __name__ == "__main__":
    main()
