"""Exemplos do livro reproduzidos com o código do projeto (seção 5.5 e capítulo 6).

Cada exemplo é refeito com src/ -- não com o código do livro -- e o resultado
vai ao lado do valor impresso, com a página. É o checkpoint de cada etapa: os
pesos carregados são os da OpenAI se o texto gerado com a seed do livro for o
mesmo; o conjunto de dados é o do livro se as contagens e os lotes baterem; o
fine-tuning é o do livro se o log de perdas e as acurácias baterem.

L1  5.5        Os pesos da OpenAI no GPTModel: configuração, tabela de tokens, texto gerado
L2  Ex. 5.5    Perdas do GPT-2 pré-treinado sobre The Verdict
L3  6.2-6.3    O conjunto de dados: contagens, balanceamento, divisão, padding, lotes
L4  6.4        O modelo pré-treinado antes do ajuste: texto e a instrução que ele não segue
L5  6.5        A cabeça de classificação e as camadas treináveis
L6  6.6        Acurácias e perdas antes do fine-tuning
L7  6.7        O fine-tuning: log, acurácias por época, acurácias finais, curvas
L8  6.8        Classificar mensagens novas

O fine-tuning da L7 leva ~10 min em CPU. O classificador resultante é gravado
em checkpoints/sprint06-classificador-spam.pth, de onde a avaliação
(avaliacao_experimentos.py) o lê.

Uso:
    python experimentos/sprint06/livro_exemplos.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comum import (  # noqa: E402
    DEVICE,
    INK_SECONDARY,
    RESULTS_DIR,
    SERIES_COLORS,
    Report,
    compact,
    curves,
    legend,
    new_axes,
    pct,
    save_figure,
    thousands,
    utf8_console,
    write_book_classifier,
)
from src.classification import (  # noqa: E402
    BOOK_CLASSIFICATION_CONFIG,
    PAD_TOKEN_ID,
    build_classifier,
    classification_accuracy,
    classification_loss,
    classify_text,
    count_trainable,
    finetune_classifier,
    load_sms_spam,
    prepare_spam_splits,
    create_classification_loaders,
    balance_by_undersampling,
    trainable_components,
)
from src.corpus import load_verdict  # noqa: E402
from src.generation import generate, text_to_token_ids, token_ids_to_text  # noqa: E402
from src.model import GPT2_CONFIGS  # noqa: E402
from src.pretrained import (  # noqa: E402
    SafetensorsFile,
    download_gpt2,
    load_pretrained_gpt2,
    pretrained_config,
)
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import create_train_val_loaders, evaluate  # noqa: E402
from tests import book_reference as livro  # noqa: E402

RESULTS_PATH = RESULTS_DIR / "livro.md"

# Tolerância das perdas do exercício 5.5: o livro imprime 16 algarismos, e a
# perda de treino é a média de 9 lotes cuja composição depende do
# embaralhamento -- a mesma ressalva da L3 da Sprint 5.
EXERCISE_5_5_TOLERANCE = 1e-5
LOSS_PRINT_TOLERANCE = 5e-4  # meia unidade na 3ª casa


class Checks:
    """Registro de cada comparação, para o resumo no topo do relatório."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, bool]] = []

    def add(self, section: str, example: str, ok: bool) -> str:
        self.rows.append((section, example, ok))
        return "sim" if ok else "**NÃO**"


def como_o_numpy_imprime(value: torch.Tensor) -> float:
    """O float32 como o NumPy o imprime num array (p. 162-163): o menor decimal
    que o identifica, com no máximo 8 casas -- lido de volta como float."""
    # np.float32, e não value.numpy(): um array 0-d seria formatado como float64.
    texto = np.format_float_positional(
        np.float32(value.item()), precision=livro.WTE_PRINT_DECIMALS, unique=True, trim="-"
    )
    return float(texto)


def same_text(obtained: str, expected: str) -> bool:
    """Compara ignorando a quantidade de espaços e quebras de linha: o livro
    imprime os textos quebrados em linhas."""
    return obtained.split() == expected.split()


def example_1_weights(report: Report, checks: Checks, bpe: BPETokenizer) -> None:
    """L1: os pesos da OpenAI dentro do GPTModel."""
    report.write("## L1 - Seção 5.5: os pesos da OpenAI no GPTModel (p. 161-167)")
    report.write()
    report.write(
        "**Exemplo do livro:** baixar os pesos do GPT-2 small, ajustar a "
        "configuração (contexto 1 024, bias em Q, K e V), copiar cada tensor para "
        "o lugar dele no `GPTModel` e gerar 25 tokens com top-k 50 e temperatura "
        "1,5, seed 123."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `download_gpt2` (o mesmo GPT-2, publicado pela "
        "OpenAI no Hugging Face em safetensors, em vez do checkpoint do "
        "TensorFlow), `pretrained_config` e `load_gpt2_weights` de "
        "`src/pretrained/`, e o `generate()` da Sprint 4."
    )
    report.write()

    cfg = pretrained_config("gpt2-small", drop_rate=0.1)
    configuracao = {
        "n_vocab": cfg.vocab_size,
        "n_ctx": cfg.context_length,
        "n_embd": cfg.emb_dim,
        "n_head": cfg.n_heads,
        "n_layer": cfg.n_layers,
    }
    linhas = []
    for chave, esperado in livro.GPT2_SETTINGS.items():
        linhas.append(
            [
                f"`{chave}`",
                str(esperado),
                str(configuracao[chave]),
                checks.add("5.5", f"configuração {chave}", configuracao[chave] == esperado),
            ]
        )
    linhas.append(
        [
            "bias em Q, K, V",
            str(livro.PRETRAINED_QKV_BIAS),
            str(cfg.qkv_bias),
            checks.add("5.5", "qkv_bias", cfg.qkv_bias == livro.PRETRAINED_QKV_BIAS),
        ]
    )
    for nome, campos in livro.GPT2_SIZES.items():
        projeto = GPT2_CONFIGS[nome]
        obtido = {"emb_dim": projeto.emb_dim, "n_layers": projeto.n_layers, "n_heads": projeto.n_heads}
        linhas.append(
            [
                nome,
                ", ".join(f"{k} {v}" for k, v in campos.items()),
                ", ".join(f"{k} {v}" for k, v in obtido.items()),
                checks.add("5.5", f"tamanho {nome}", obtido == campos),
            ]
        )
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)

    caminho = download_gpt2("gpt2-small")
    with SafetensorsFile(caminho) as pesos:
        wte = pesos["wte.weight"]
    linhas = [
        [
            "shape de `wte`",
            str(livro.WTE_SHAPE),
            str(tuple(wte.shape)),
            checks.add("5.5", "shape da tabela de tokens", tuple(wte.shape) == livro.WTE_SHAPE),
        ]
    ]
    for linha, (primeiro, ultimos) in livro.WTE_PRINTED_ROWS.items():
        obtido = [como_o_numpy_imprime(v) for v in torch.cat([wte[linha, :1], wte[linha, -3:]])]
        linhas.append(
            [
                f"`wte[{linha}]` (1º e 3 últimos)",
                " ".join(str(v) for v in (primeiro, *ultimos)),
                " ".join(str(v) for v in obtido),
                checks.add("5.5", f"valores de wte[{linha}]", obtido == [primeiro, *ultimos]),
            ]
        )
    report.write(
        "A tabela de tokens do arquivo, comparada com a impressa nas p. 162-163. "
        "O NumPy imprime cada float32 com o menor decimal que o identifica, "
        "limitado a 8 casas; o valor do arquivo, formatado do mesmo jeito, tem que "
        "dar exatamente o impresso. É a prova de que o arquivo do Hugging Face traz "
        "os mesmos números do checkpoint da OpenAI que o livro baixa:"
    )
    report.write()
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)

    modelo = load_pretrained_gpt2("gpt2-small", drop_rate=0.1)
    torch.manual_seed(livro.BOOK_SEED)
    ids = generate(
        modelo,
        text_to_token_ids(livro.PRETRAINED_PROMPT, bpe),
        livro.PRETRAINED_NEW_TOKENS,
        top_k=livro.PRETRAINED_TOP_K,
        temperature=livro.PRETRAINED_TEMPERATURE,
    )
    texto = token_ids_to_text(ids, bpe)
    report.table(
        ["exemplo", "livro (p. 167)", "obtido", "confere"],
        [
            [
                "texto gerado",
                f"`{compact(livro.PRETRAINED_OUTPUT_TEXT)}`",
                f"`{compact(texto)}`",
                checks.add("5.5", "texto gerado com os pesos da OpenAI", texto == livro.PRETRAINED_OUTPUT_TEXT),
            ]
        ],
    )
    report.write(
        f"O modelo tem {thousands(modelo.parameter_count())} parâmetros: os "
        "124 M do GPT-2 com a tabela de tokens copiada para a cabeça de saída "
        "(sem weight tying, como no livro). O texto coincide caractere a "
        "caractere, quebras de linha inclusive."
    )
    report.write()


def example_2_verdict_losses(report: Report, checks: Checks, bpe: BPETokenizer) -> None:
    """L2: exercício 5.5, as perdas do modelo pré-treinado sobre The Verdict."""
    report.write("## L2 - Exercício 5.5: perdas do GPT-2 pré-treinado sobre The Verdict (p. 305)")
    report.write()
    report.write(
        "**Exemplo do livro:** a perda de treino e de validação do GPT-2 small "
        "com os pesos da OpenAI, sobre os loaders do capítulo 5 (contexto 256, "
        "lotes de 2, conjuntos inteiros)."
    )
    report.write()

    treino, validacao = create_train_val_loaders(
        load_verdict(),
        bpe,
        context_length=livro.CH5_CONTEXT_LENGTH,
        batch_size=livro.LOADER_BATCH_SIZE,
        train_ratio=livro.TRAIN_RATIO,
    )
    modelo = load_pretrained_gpt2("gpt2-small")
    torch.manual_seed(livro.BOOK_SEED)
    perda_treino, perda_validacao = evaluate(modelo, treino, validacao)

    report.table(
        ["perda", "livro", "obtido", "diferença", "confere"],
        [
            [
                "treino",
                f"{livro.PRETRAINED_TRAIN_LOSS:.15f}",
                f"{perda_treino:.15f}",
                f"{perda_treino - livro.PRETRAINED_TRAIN_LOSS:+.1e}",
                checks.add(
                    "Ex. 5.5",
                    "perda de treino pré-treinada",
                    abs(perda_treino - livro.PRETRAINED_TRAIN_LOSS) < EXERCISE_5_5_TOLERANCE,
                ),
            ],
            [
                "validação",
                f"{livro.PRETRAINED_VAL_LOSS:.15f}",
                f"{perda_validacao:.15f}",
                f"{perda_validacao - livro.PRETRAINED_VAL_LOSS:+.1e}",
                checks.add(
                    "Ex. 5.5",
                    "perda de validação pré-treinada",
                    abs(perda_validacao - livro.PRETRAINED_VAL_LOSS) < EXERCISE_5_5_TOLERANCE,
                ),
            ],
        ],
    )
    report.write(
        f"Tolerância de {EXERCISE_5_5_TOLERANCE:.0e}: a perda de treino é a média "
        "de 9 lotes em float32, e qual sequência cai em qual lote depende do "
        "embaralhamento. Para comparação, o modelo do capítulo 5 treinado 10 "
        f"épocas no próprio conto termina com validação {livro.TRAINING_LOG[85][2]:.3f} "
        "(p. 150); o pré-treinado, que nunca foi ajustado ao conto, fica em "
        f"{perda_validacao:.3f}."
    )
    report.write()


def example_3_dataset(report: Report, checks: Checks, bpe: BPETokenizer):
    """L3: o conjunto de dados e os loaders do capítulo 6."""
    report.write("## L3 - Seções 6.2 e 6.3: o conjunto de dados e os lotes (p. 172-181)")
    report.write()
    report.write(
        "**Exemplo do livro:** baixar o SMS Spam Collection, balancear por "
        "subamostragem (`random_state=123`), dividir 70/10/20, completar as "
        "mensagens com `<|endoftext|>` até a maior do treino e montar lotes de 8."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `load_sms_spam`, `balance_by_undersampling`, "
        "`random_split` e `create_classification_loaders` de "
        "`src/classification/data.py`, sem pandas: o sorteio do pandas é "
        "chamado direto no NumPy (`RandomState(123).choice`)."
    )
    report.write()

    linhas_brutas = load_sms_spam()
    contagem = {rotulo: sum(r == rotulo for r, _ in linhas_brutas) for rotulo in ("ham", "spam")}
    balanceado, descartado = balance_by_undersampling(linhas_brutas)
    contagem_bal = {
        "ham": sum(e.label == 0 for e in balanceado),
        "spam": sum(e.label == 1 for e in balanceado),
    }
    splits = prepare_spam_splits()

    torch.manual_seed(livro.BOOK_SEED)
    loaders = create_classification_loaders(splits, bpe, batch_size=livro.CLASSIFICATION_BATCH_SIZE)
    for entradas, rotulos in loaders.train:
        pass

    pad = bpe.encode(livro.PAD_TOKEN)
    figura = {texto: bpe.encode(texto) for texto in livro.FIGURE_6_6}

    linhas = [
        ["mensagens no arquivo", thousands(livro.SPAM_ROWS), thousands(len(linhas_brutas)),
         checks.add("6.2", "mensagens no arquivo", len(linhas_brutas) == livro.SPAM_ROWS)],
        ["ham / spam", f"{livro.SPAM_COUNTS['ham']} / {livro.SPAM_COUNTS['spam']}",
         f"{contagem['ham']} / {contagem['spam']}",
         checks.add("6.2", "contagem por classe", contagem == livro.SPAM_COUNTS)],
        ["balanceado: ham / spam", f"{livro.BALANCED_COUNTS['ham']} / {livro.BALANCED_COUNTS['spam']}",
         f"{contagem_bal['ham']} / {contagem_bal['spam']}",
         checks.add("6.2", "contagem balanceada", contagem_bal == livro.BALANCED_COUNTS)],
        ["Token ID do padding", str(livro.PAD_TOKEN_IDS), str(pad),
         checks.add("6.3", "Token ID de <|endoftext|>", pad == livro.PAD_TOKEN_IDS == [PAD_TOKEN_ID])],
    ]
    for texto, ids in figura.items():
        linhas.append(
            [f"figura 6.6: `{texto}`", str(livro.FIGURE_6_6[texto]), str(ids),
             checks.add("6.3", f"figura 6.6: {texto}", ids == livro.FIGURE_6_6[texto])]
        )
    linhas += [
        ["maior mensagem do treino (tokens)", str(livro.TRAIN_MAX_LENGTH), str(loaders.max_length),
         checks.add("6.3", "max_length do treino", loaders.max_length == livro.TRAIN_MAX_LENGTH)],
        ["shape de um lote de entradas", str(livro.INPUT_BATCH_SHAPE), str(tuple(entradas.shape)),
         checks.add("6.3", "shape do lote", tuple(entradas.shape) == livro.INPUT_BATCH_SHAPE)],
        ["shape de um lote de rótulos", str(livro.LABEL_BATCH_SHAPE), str(tuple(rotulos.shape)),
         checks.add("6.3", "shape dos rótulos", tuple(rotulos.shape) == livro.LABEL_BATCH_SHAPE)],
    ]
    obtidos = {"train": len(loaders.train), "validation": len(loaders.validation), "test": len(loaders.test)}
    for nome, esperado in livro.SPAM_BATCHES.items():
        linhas.append(
            [f"lotes de {nome}", str(esperado), str(obtidos[nome]),
             checks.add("6.3", f"lotes de {nome}", obtidos[nome] == esperado)]
        )
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)

    report.write(
        f"Divisão: {len(splits.train)} mensagens de treino, {len(splits.validation)} de "
        f"validação e {len(splits.test)} de teste; as {thousands(len(descartado))} ham que o "
        "balanceamento deixou de fora não entram em nenhum dos três (o Entregável 4 as usa). "
        "O livro não imprime as mensagens de cada conjunto; a igualdade com o pandas foi "
        "conferida à parte, mensagem a mensagem, e é ela que faz os números das L6 e L7 baterem."
    )
    report.write()
    return splits, loaders


def example_4_pretrained_behaviour(report: Report, checks: Checks, bpe: BPETokenizer) -> None:
    """L4: o modelo pré-treinado gera texto, mas não segue a instrução."""
    report.write("## L4 - Seção 6.4: o modelo pré-treinado antes do ajuste (p. 181-183)")
    report.write()
    modelo = load_pretrained_gpt2("gpt2-small")
    gulosa = token_ids_to_text(
        generate(modelo, text_to_token_ids(livro.FT_GREEDY_PROMPT, bpe), livro.FT_GREEDY_NEW_TOKENS), bpe
    )
    instrucao = token_ids_to_text(
        generate(modelo, text_to_token_ids(livro.SPAM_PROMPT, bpe), livro.SPAM_PROMPT_NEW_TOKENS), bpe
    )
    report.table(
        ["exemplo", "livro", "obtido", "confere"],
        [
            ["geração gulosa, 15 tokens (p. 182)", f"`{compact(livro.FT_GREEDY_OUTPUT)}`", f"`{compact(gulosa)}`",
             checks.add("6.4", "geração gulosa", gulosa == livro.FT_GREEDY_OUTPUT)],
            ["pergunta se é spam, 23 tokens (p. 183)", f"`{compact(livro.SPAM_PROMPT_OUTPUT)}`",
             f"`{compact(instrucao)}`",
             checks.add("6.4", "resposta à pergunta de spam", instrucao == livro.SPAM_PROMPT_OUTPUT)],
        ],
    )
    report.write(
        "O modelo continua o texto com fluência, mas, perguntado se a mensagem é "
        "spam, repete a pergunta em vez de responder: o pré-treino ensinou a "
        "continuar texto, não a seguir instruções."
    )
    report.write()


def example_5_head(report: Report, checks: Checks, bpe: BPETokenizer):
    """L5: a cabeça nova e as camadas treináveis."""
    report.write("## L5 - Seção 6.5: a cabeça de classificação (p. 183-190)")
    report.write()
    report.write(
        "**Exemplo do livro:** congelar o modelo, trocar `out_head` por uma "
        "`Linear(768, 2)` sorteada com seed 123, liberar o último bloco e a "
        "norma final, e passar `Do you have time` pelo modelo."
    )
    report.write()
    modelo = build_classifier(BOOK_CLASSIFICATION_CONFIG, DEVICE)
    ids = torch.tensor(bpe.encode(livro.HEAD_INPUT_TEXT)).unsqueeze(0)
    with torch.no_grad():
        saida = modelo(ids)[0]
    rotulo = int(saida[-1].argmax())

    linhas = [
        ["Token IDs", str(livro.HEAD_INPUT_IDS), str(ids.tolist()),
         checks.add("6.5", "Token IDs de Do you have time", ids.tolist() == livro.HEAD_INPUT_IDS)],
        ["shape da saída", f"(1, 4, {livro.NUM_CLASSES})", str(tuple(modelo(ids).shape)),
         checks.add("6.5", "shape da saída", tuple(modelo(ids).shape) == (1, 4, livro.NUM_CLASSES))],
    ]
    for posicao, esperado in enumerate(livro.HEAD_OUTPUTS):
        obtido = saida[posicao].tolist()
        ok = all(abs(o - e) <= livro.PRINT_TOLERANCE for o, e in zip(obtido, esperado))
        linhas.append(
            [f"logits da posição {posicao}", " ".join(f"{v:.4f}" for v in esperado),
             " ".join(f"{v:.4f}" for v in obtido),
             checks.add("6.5", f"logits da posição {posicao}", ok)]
        )
    linhas.append(
        ["classe prevista (última posição)", str(livro.HEAD_PREDICTED_LABEL), str(rotulo),
         checks.add("6.5", "classe prevista", rotulo == livro.HEAD_PREDICTED_LABEL)]
    )
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)

    contagem = count_trainable(modelo)
    partes = trainable_components(modelo)
    livres = [nome for nome, treina in partes.items() if treina]
    report.write(
        f"Treináveis: {thousands(contagem.trainable)} de {thousands(contagem.total)} "
        f"parâmetros ({pct(contagem.fraction)}) -- {', '.join(livres)} (figura 6.10). "
        "O livro não imprime a contagem."
    )
    report.write()
    return modelo


def example_6_initial(report: Report, checks: Checks, modelo, loaders) -> None:
    """L6: acurácias e perdas antes do fine-tuning."""
    report.write("## L6 - Seção 6.6: acurácia e perda antes do fine-tuning (p. 190-194)")
    report.write()
    report.write(
        "**Exemplo do livro:** seed 123, acurácia sobre 10 lotes de cada "
        "conjunto e, em seguida, a perda sobre 5 lotes."
    )
    report.write()
    conjuntos = {"train": loaders.train, "validation": loaders.validation, "test": loaders.test}

    torch.manual_seed(livro.BOOK_SEED)
    acuracias = {n: classification_accuracy(modelo, l, livro.INITIAL_ACCURACY_BATCHES) for n, l in conjuntos.items()}
    perdas = {n: classification_loss(modelo, l, livro.INITIAL_LOSS_BATCHES) for n, l in conjuntos.items()}

    linhas = []
    for nome in conjuntos:
        esperado, obtido = livro.INITIAL_ACCURACIES[nome], acuracias[nome]
        linhas.append(
            [f"acurácia de {nome}", pct(esperado), pct(obtido),
             checks.add("6.6", f"acurácia inicial de {nome}", abs(obtido - esperado) < livro.ACCURACY_PRINT_TOLERANCE)]
        )
    for nome in conjuntos:
        esperado, obtido = livro.INITIAL_CLASSIFICATION_LOSSES[nome], perdas[nome]
        linhas.append(
            [f"perda de {nome}", f"{esperado:.3f}", f"{obtido:.3f}",
             checks.add("6.6", f"perda inicial de {nome}", abs(obtido - esperado) < LOSS_PRINT_TOLERANCE)]
        )
    report.table(["grandeza", "livro", "obtido", "confere"], linhas)
    report.write(
        "Acurácias perto de 50%, o acerto de quem chuta numa tarefa balanceada: a "
        "cabeça é aleatória, e o corpo pré-treinado ainda não foi orientado para a tarefa."
    )
    report.write()


def example_7_finetuning(report: Report, checks: Checks, modelo, loaders):
    """L7: o fine-tuning de 5 épocas."""
    report.write("## L7 - Seção 6.7: o fine-tuning (p. 194-200)")
    report.write()
    cfg = BOOK_CLASSIFICATION_CONFIG
    report.write(
        f"**Exemplo do livro:** seed 123, AdamW com lr {cfg.learning_rate:g} e weight "
        f"decay {cfg.weight_decay}, {cfg.num_epochs} épocas, avaliação a cada "
        f"{cfg.eval_freq} passos sobre {cfg.eval_iter} lotes."
    )
    report.write()
    report.write(
        "**Como foi refeito:** `finetune_classifier(BOOK_CLASSIFICATION_CONFIG, ...)` "
        "sobre o modelo da L5, depois das medições da L6 (a seed do treino "
        "vem de novo antes do otimizador, como no livro)."
    )
    report.write()

    run = finetune_classifier(cfg, loaders.train, loaders.validation, DEVICE, model=modelo)
    historico = run.history

    linhas = []
    for i, passo in enumerate(historico.steps):
        epoca, treino_livro, validacao_livro = livro.FT_TRAINING_LOG.get(passo, (None, None, None))
        ok = (
            epoca == historico.epochs[i]
            and abs(historico.train_losses[i] - treino_livro) < LOSS_PRINT_TOLERANCE
            and abs(historico.val_losses[i] - validacao_livro) < LOSS_PRINT_TOLERANCE
        ) if epoca is not None else False
        linhas.append(
            [str(historico.epochs[i]), f"{passo:06d}", thousands(historico.examples_seen[i]),
             f"{historico.train_losses[i]:.3f}", f"{historico.val_losses[i]:.3f}",
             f"{treino_livro:.3f} / {validacao_livro:.3f}" if epoca else "-",
             checks.add("6.7", f"log do passo {passo}", ok)]
        )
    report.write("**Log do treino:**")
    report.write()
    report.table(
        ["época", "passo", "exemplos vistos", "treino", "validação", "livro (treino / validação)", "confere"],
        linhas,
    )

    linhas = []
    for epoca, (treino_livro, validacao_livro) in livro.FT_EPOCH_ACCURACIES.items():
        treino, validacao = historico.train_accuracies[epoca - 1], historico.val_accuracies[epoca - 1]
        ok = abs(treino - treino_livro) < livro.ACCURACY_PRINT_TOLERANCE and abs(validacao - validacao_livro) < livro.ACCURACY_PRINT_TOLERANCE
        linhas.append(
            [str(epoca), pct(treino), pct(validacao), f"{pct(treino_livro)} / {pct(validacao_livro)}",
             checks.add("6.7", f"acurácias da época {epoca}", ok)]
        )
    report.write("**Acurácias do fim de cada época** (5 lotes de cada conjunto):")
    report.write()
    report.table(["época", "treino", "validação", "livro (treino / validação)", "confere"], linhas)

    conjuntos = {"train": loaders.train, "validation": loaders.validation, "test": loaders.test}
    finais = {n: classification_accuracy(run.model, l) for n, l in conjuntos.items()}
    linhas = []
    for nome, esperado in livro.FINAL_ACCURACIES.items():
        linhas.append(
            [nome, pct(esperado), pct(finais[nome]),
             checks.add("6.7", f"acurácia final de {nome}", abs(finais[nome] - esperado) < livro.ACCURACY_PRINT_TOLERANCE)]
        )
    report.write("**Acurácias sobre os conjuntos inteiros** (p. 200):")
    report.write()
    report.table(["conjunto", "livro", "obtido", "confere"], linhas)

    report.write(
        f"Tempo: {run.seconds / 60:.2f} min em CPU "
        f"({', '.join(f'{s:.0f}' for s in historico.epoch_seconds)} s por época). "
        f"O livro cita {livro.FT_MINUTES} min num MacBook Air M3."
    )
    report.write()

    passos_por_epoca = len(loaders.train)
    for tipo, nome, titulo in (
        ("loss", "livro-perdas.png", "Perdas de treino e validação (figura 6.16 do livro)"),
        ("accuracy", "livro-acuracias.png", "Acurácias de treino e validação (figura 6.17 do livro)"),
    ):
        figura, eixo = new_axes(7.0, 3.6)
        curves(eixo, historico, passos_por_epoca, SERIES_COLORS[0], kind=tipo)
        if tipo == "loss":
            eixo.set_ylim(bottom=0)
            topo = eixo.twiny()
            topo.plot(historico.examples_seen, historico.train_losses, alpha=0)
            topo.set_xlabel("exemplos vistos", color=INK_SECONDARY)
            topo.tick_params(colors=INK_SECONDARY, labelsize=9)
            for lado in ("top", "right"):
                topo.spines[lado].set_visible(False)
        eixo.set_title(titulo, fontsize=10)
        legend(eixo, loc="best")
        report.figure(save_figure(figura, nome), titulo)
    report.write("Os valores das duas figuras são os das tabelas acima.")
    report.write()

    caminho = write_book_classifier(run, loaders.max_length)
    report.write(
        f"O classificador ajustado foi gravado em `checkpoints/{caminho.name}` "
        "(fora do controle de versão), de onde `avaliacao_experimentos.py` o lê."
    )
    report.write()
    return run.model


def example_8_new_messages(report: Report, checks: Checks, modelo, bpe: BPETokenizer, max_length: int) -> None:
    """L8: classify_review nas duas mensagens do livro."""
    report.write("## L8 - Seção 6.8: classificar mensagens novas (p. 200-202)")
    report.write()
    linhas = []
    for texto, esperado in livro.CLASSIFY_EXAMPLES.items():
        classe, probabilidade = classify_text(modelo, bpe, texto, max_length)
        linhas.append(
            [f"`{texto}`", esperado, f"{classe} ({pct(probabilidade, 1)})",
             checks.add("6.8", f"classificação: {texto[:20]}...", classe == esperado)]
        )
    report.table(["mensagem", "livro", "obtido (confiança)", "confere"], linhas)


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


def main() -> None:
    utf8_console()
    report = Report(RESULTS_PATH)
    checks = Checks()
    bpe = BPETokenizer()
    inicio = time.perf_counter()

    report.write("# Sprint 6 - Exemplos do livro reproduzidos (seção 5.5 e capítulo 6)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/livro_exemplos.py`. Não editar à mão: rode o script novamente."
    )
    report.write()
    report.write(
        "Cada exemplo foi refeito com o código de `src/`, com a seed do livro "
        "(123) e em CPU, e comparado com o valor impresso. Valores de 4 casas "
        "conferem com tolerância de meia unidade na última casa; perdas do log, "
        "na 3ª casa; acurácias, nos dois decimais do percentual; Token IDs, "
        "contagens e textos, com igualdade exata. Fonte dos valores do livro: "
        "`tests/book_reference.py`."
    )
    report.write()
    resumo = report.mark()

    example_1_weights(report, checks, bpe)
    example_2_verdict_losses(report, checks, bpe)
    _, loaders = example_3_dataset(report, checks, bpe)
    example_4_pretrained_behaviour(report, checks, bpe)
    modelo = example_5_head(report, checks, bpe)
    example_6_initial(report, checks, modelo, loaders)
    modelo = example_7_finetuning(report, checks, modelo, loaders)
    example_8_new_messages(report, checks, modelo, bpe, loaders.max_length)

    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    write_summary(report, checks, resumo)
    report.save()


if __name__ == "__main__":
    main()
