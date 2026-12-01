"""Checkpoints do livro, seção 5.5 e capítulo 6: pesos da OpenAI e classificação.

A mesma ideia de tests/test_book_checkpoints_ch5.py: cada teste refaz um
exemplo do livro com o código de src/ e compara com o valor impresso, guardado
em tests/book_reference.py com a página.

O que fica protegido aqui:

- 5.5: a configuração que os pesos exigem, a tabela de tokens do arquivo (os
  valores impressos nas p. 162-163) e o texto gerado com top-k e temperatura
  (p. 167). É o que prova que o arquivo do Hugging Face traz os mesmos números
  do checkpoint da OpenAI, e que a tabela de correspondência os põe no lugar
  certo -- um peso trocado e o texto seria outro.
- Exercício 5.5: as perdas do modelo pré-treinado sobre The Verdict.
- 6.2 e 6.3: contagens do conjunto, balanceamento, padding, lotes.
- 6.4: o modelo pré-treinado gera texto, mas não segue a instrução.
- 6.5: os logits da cabeça nova, sorteada com seed 123.
- 6.6: acurácias e perdas antes do fine-tuning.
- 6.7: a primeira avaliação do treino (passo 0). Ela só bate se o laço fizer
  as mesmas operações, na mesma ordem e com os mesmos sorteios do livro.

O fine-tuning completo (log inteiro, acurácias finais, classificação de
mensagens novas) leva ~10 min e fica em experimentos/sprint06/livro_exemplos.py.

Na primeira execução, os pesos do GPT-2 small (523 MB) e o SMS Spam
Collection (200 kB) são baixados para checkpoints/ e data/. Leva cerca de um
minuto depois disso; cada teste monta o seu modelo, para só um existir por vez.

Uso:
    python tests/test_book_checkpoints_ch6.py
    pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classification import (  # noqa: E402
    BOOK_CLASSIFICATION_CONFIG,
    LABEL_IDS,
    PAD_TOKEN_ID,
    balance_by_undersampling,
    build_classifier,
    classification_accuracy,
    classification_batch_loss,
    classification_loss,
    create_classification_loaders,
    create_classification_optimizer,
    evaluate_classifier,
    load_sms_spam,
    prepare_spam_splits,
)
from src.corpus import load_verdict  # noqa: E402
from src.generation import generate, text_to_token_ids, token_ids_to_text  # noqa: E402
from src.model import GPT2_CONFIGS  # noqa: E402
from src.pretrained import SafetensorsFile, download_gpt2, load_pretrained_gpt2, pretrained_config  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import create_train_val_loaders, evaluate  # noqa: E402
from tests import book_reference as livro  # noqa: E402

# O exercício 5.5 imprime as perdas com 16 algarismos; a de treino é a média
# de 9 lotes em float32 cuja composição depende do embaralhamento.
EXERCISE_5_5_TOLERANCE = 1e-5
LOSS_PRINT_TOLERANCE = 5e-4


def como_o_numpy_imprime(value: torch.Tensor) -> float:
    """O float32 como o NumPy o imprime num array (p. 162-163): o menor decimal
    que o identifica, com no máximo 8 casas -- lido de volta como float."""
    # np.float32, e não value.numpy(): um array 0-d seria formatado como float64.
    texto = np.format_float_positional(
        np.float32(value.item()), precision=livro.WTE_PRINT_DECIMALS, unique=True, trim="-"
    )
    return float(texto)


def loaders_do_capitulo():
    torch.manual_seed(livro.BOOK_SEED)
    return create_classification_loaders(prepare_spam_splits(), BPETokenizer(), livro.CLASSIFICATION_BATCH_SIZE)


def test_5_5_configuracao_dos_pesos() -> None:
    cfg = pretrained_config("gpt2-small")
    obtido = {
        "n_vocab": cfg.vocab_size,
        "n_ctx": cfg.context_length,
        "n_embd": cfg.emb_dim,
        "n_head": cfg.n_heads,
        "n_layer": cfg.n_layers,
    }
    assert obtido == livro.GPT2_SETTINGS
    assert cfg.context_length == livro.PRETRAINED_CONTEXT_LENGTH
    assert cfg.qkv_bias == livro.PRETRAINED_QKV_BIAS
    for nome, campos in livro.GPT2_SIZES.items():
        projeto = GPT2_CONFIGS[nome]
        assert {"emb_dim": projeto.emb_dim, "n_layers": projeto.n_layers, "n_heads": projeto.n_heads} == campos


def test_5_5_tabela_de_tokens_e_a_da_openai() -> None:
    with SafetensorsFile(download_gpt2("gpt2-small")) as pesos:
        wte = pesos["wte.weight"]
    assert tuple(wte.shape) == livro.WTE_SHAPE
    for linha, (primeiro, ultimos) in livro.WTE_PRINTED_ROWS.items():
        obtido = [como_o_numpy_imprime(v) for v in torch.cat([wte[linha, :1], wte[linha, -3:]])]
        assert obtido == [primeiro, *ultimos], (linha, obtido)


def test_5_5_texto_gerado_com_os_pesos() -> None:
    modelo = load_pretrained_gpt2("gpt2-small", drop_rate=0.1)
    tokenizer = BPETokenizer()
    torch.manual_seed(livro.BOOK_SEED)
    ids = generate(
        modelo,
        text_to_token_ids(livro.PRETRAINED_PROMPT, tokenizer),
        livro.PRETRAINED_NEW_TOKENS,
        top_k=livro.PRETRAINED_TOP_K,
        temperature=livro.PRETRAINED_TEMPERATURE,
    )
    assert token_ids_to_text(ids, tokenizer) == livro.PRETRAINED_OUTPUT_TEXT


def test_ex_5_5_perdas_no_verdict() -> None:
    treino, validacao = create_train_val_loaders(
        load_verdict(),
        BPETokenizer(),
        context_length=livro.CH5_CONTEXT_LENGTH,
        batch_size=livro.LOADER_BATCH_SIZE,
        train_ratio=livro.TRAIN_RATIO,
    )
    torch.manual_seed(livro.BOOK_SEED)
    perda_treino, perda_validacao = evaluate(load_pretrained_gpt2("gpt2-small"), treino, validacao)
    assert abs(perda_treino - livro.PRETRAINED_TRAIN_LOSS) < EXERCISE_5_5_TOLERANCE
    assert abs(perda_validacao - livro.PRETRAINED_VAL_LOSS) < EXERCISE_5_5_TOLERANCE


def test_6_2_conjunto_de_dados() -> None:
    linhas = load_sms_spam()
    assert len(linhas) == livro.SPAM_ROWS
    assert {r: sum(rotulo == r for rotulo, _ in linhas) for r in ("ham", "spam")} == livro.SPAM_COUNTS
    assert LABEL_IDS == livro.SPAM_LABEL_IDS

    balanceado, descartado = balance_by_undersampling(linhas)
    assert sum(e.label == 0 for e in balanceado) == livro.BALANCED_COUNTS["ham"]
    assert sum(e.label == 1 for e in balanceado) == livro.BALANCED_COUNTS["spam"]
    assert len(descartado) == livro.SPAM_COUNTS["ham"] - livro.BALANCED_COUNTS["ham"]


def test_6_3_padding_e_lotes() -> None:
    tokenizer = BPETokenizer()
    assert tokenizer.encode(livro.PAD_TOKEN) == livro.PAD_TOKEN_IDS == [PAD_TOKEN_ID]
    for texto, ids in livro.FIGURE_6_6.items():
        assert tokenizer.encode(texto) == ids

    loaders = loaders_do_capitulo()
    assert loaders.max_length == livro.TRAIN_MAX_LENGTH
    assert {
        "train": len(loaders.train),
        "validation": len(loaders.validation),
        "test": len(loaders.test),
    } == livro.SPAM_BATCHES
    entradas, rotulos = next(iter(loaders.train))
    assert tuple(entradas.shape) == livro.INPUT_BATCH_SHAPE
    assert tuple(rotulos.shape) == livro.LABEL_BATCH_SHAPE


def test_6_4_modelo_antes_do_ajuste() -> None:
    modelo = load_pretrained_gpt2("gpt2-small")
    tokenizer = BPETokenizer()
    gulosa = generate(modelo, text_to_token_ids(livro.FT_GREEDY_PROMPT, tokenizer), livro.FT_GREEDY_NEW_TOKENS)
    assert token_ids_to_text(gulosa, tokenizer) == livro.FT_GREEDY_OUTPUT
    pergunta = generate(modelo, text_to_token_ids(livro.SPAM_PROMPT, tokenizer), livro.SPAM_PROMPT_NEW_TOKENS)
    assert token_ids_to_text(pergunta, tokenizer) == livro.SPAM_PROMPT_OUTPUT


def test_6_5_cabeca_de_classificacao() -> None:
    modelo = build_classifier(BOOK_CLASSIFICATION_CONFIG)
    ids = torch.tensor(BPETokenizer().encode(livro.HEAD_INPUT_TEXT)).unsqueeze(0)
    assert ids.tolist() == livro.HEAD_INPUT_IDS
    with torch.no_grad():
        saida = modelo(ids)[0]
    assert torch.allclose(saida, torch.tensor(livro.HEAD_OUTPUTS), atol=livro.PRINT_TOLERANCE)
    assert int(saida[-1].argmax()) == livro.HEAD_PREDICTED_LABEL


def test_6_6_acuracias_e_perdas_iniciais() -> None:
    modelo = build_classifier(BOOK_CLASSIFICATION_CONFIG)
    loaders = loaders_do_capitulo()
    conjuntos = {"train": loaders.train, "validation": loaders.validation, "test": loaders.test}

    torch.manual_seed(livro.BOOK_SEED)
    for nome, loader in conjuntos.items():
        acuracia = classification_accuracy(modelo, loader, livro.INITIAL_ACCURACY_BATCHES)
        assert abs(acuracia - livro.INITIAL_ACCURACIES[nome]) < livro.ACCURACY_PRINT_TOLERANCE, nome
    for nome, loader in conjuntos.items():
        perda = classification_loss(modelo, loader, livro.INITIAL_LOSS_BATCHES)
        assert abs(perda - livro.INITIAL_CLASSIFICATION_LOSSES[nome]) < LOSS_PRINT_TOLERANCE, nome


def test_6_7_hiperparametros_e_primeira_avaliacao() -> None:
    cfg = BOOK_CLASSIFICATION_CONFIG
    assert (cfg.learning_rate, cfg.weight_decay, cfg.num_epochs) == (
        livro.FT_LEARNING_RATE,
        livro.FT_WEIGHT_DECAY,
        livro.FT_NUM_EPOCHS,
    )
    assert (cfg.eval_freq, cfg.eval_iter, cfg.batch_size) == (
        livro.FT_EVAL_FREQ,
        livro.FT_EVAL_ITER,
        livro.CLASSIFICATION_BATCH_SIZE,
    )

    # O primeiro passo do laço, à mão: train_classifier avalia sobre o mesmo
    # loader em que treina, e aqui o treino para depois de 1 lote enquanto a
    # avaliação precisa de 5. A ordem dos sorteios é a do laço: seed, iterador
    # da época (embaralha), passo, iteradores da avaliação.
    loaders = loaders_do_capitulo()
    modelo = build_classifier(cfg)
    torch.manual_seed(cfg.seed)
    otimizador = create_classification_optimizer(modelo, cfg)
    modelo.train()
    entradas, rotulos = next(iter(loaders.train))
    otimizador.zero_grad()
    classification_batch_loss(modelo, entradas, rotulos).backward()
    otimizador.step()
    treino, validacao = evaluate_classifier(modelo, loaders.train, loaders.validation, cfg.eval_iter)

    epoca, treino_livro, validacao_livro = livro.FT_TRAINING_LOG[0]
    assert epoca == 1
    assert abs(treino - treino_livro) < LOSS_PRINT_TOLERANCE, treino
    assert abs(validacao - validacao_livro) < LOSS_PRINT_TOLERANCE, validacao


def main() -> int:
    """Roda todos os testes deste arquivo sem depender de pytest."""
    tests = [
        (name, function)
        for name, function in sorted(globals().items())
        if name.startswith("test_") and callable(function)
    ]

    failures = 0
    for name, function in tests:
        try:
            function()
        except Exception as error:  # noqa: BLE001 - relatorio, nao tratamento
            failures += 1
            print(f"FALHOU  {name}: {type(error).__name__}: {error}")
        else:
            print(f"ok      {name}")

    print(f"\n{len(tests) - failures}/{len(tests)} testes passaram")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
