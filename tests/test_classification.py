"""Testes do fine-tuning para classificação (Sprint 6, capítulo 6).

O que fica protegido aqui, sem download:

- Dados: o sorteio é o do pandas (df.sample com random_state); o
  balanceamento junta as ham sorteadas e as spam na ordem do livro e devolve
  à parte as ham descartadas, sem sobreposição; a divisão trunca os tamanhos
  como o livro; o padding completa e corta no tamanho pedido; os loaders têm
  os padrões do livro (treino embaralhado sem lote incompleto).
- Modelo: a cabeça nova tem o shape das classes; o congelamento deixa
  treinável exatamente o topo pedido, e o backward não chega ao resto.
- Métricas: a perda e a acurácia olham só a posição escolhida; matriz de
  confusão, precisão, revocação e F1 conferem com a conta à mão; avaliar
  devolve o modelo no modo em que estava.
- Treino: um GPT minúsculo aprende uma tarefa sintética (há o token 7 na
  sequência?); o histórico tem as contagens certas; duas execuções com a
  mesma seed são idênticas; o otimizador só recebe os parâmetros treináveis.
- Salvar e carregar: o classificador volta com os mesmos logits.

Os números do livro (contagens do conjunto, lotes, logits da cabeça,
acurácias e perdas iniciais) estão em tests/test_book_checkpoints_ch6.py.

Uso:
    python tests/test_classification.py
    pytest tests/
"""

import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler, SequentialSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classification import (  # noqa: E402
    ClassificationConfig,
    ClassificationDataset,
    Example,
    SpamSplits,
    add_classification_head,
    balance_by_undersampling,
    binary_metrics,
    classification_accuracy,
    classification_batch_loss,
    classification_loss,
    classify_text,
    confusion_matrix,
    count_trainable,
    create_classification_loaders,
    create_classification_optimizer,
    finetune_classifier,
    freeze_for_classification,
    load_classifier,
    predict,
    random_split,
    sample_positions,
    save_classifier,
    trainable_components,
)
from src.model import GPTConfig, GPTModel  # noqa: E402

SEED = 42

# Vocabulário de 10 "palavras" (os dígitos), contexto 12.
TINY = GPTConfig(vocab_size=10, context_length=12, emb_dim=16, n_heads=2, n_layers=3, qkv_bias=True)
PAD = 0
MARK = 7  # a tarefa sintética: a sequência tem o token 7?


class DigitTokenizer:
    """Cada dígito é um token: "4071" -> [4, 0, 7, 1]."""

    def encode(self, text: str) -> list[int]:
        return [int(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(str(i) for i in ids)


def exemplos_sinteticos(quantidade: int, seed: int) -> list[Example]:
    """Sequências de 3 a 10 dígitos de 1 a 9; rótulo 1 se houver um 7."""
    gerador = torch.Generator().manual_seed(seed)
    exemplos = []
    for _ in range(quantidade):
        tamanho = int(torch.randint(3, 11, (1,), generator=gerador))
        digitos = torch.randint(1, 10, (tamanho,), generator=gerador).tolist()
        texto = "".join(str(d) for d in digitos)
        exemplos.append(Example(texto, int(MARK in digitos)))
    return exemplos


def splits_sinteticos() -> SpamSplits:
    return SpamSplits(
        train=tuple(exemplos_sinteticos(240, 1)),
        validation=tuple(exemplos_sinteticos(48, 2)),
        test=tuple(exemplos_sinteticos(48, 3)),
        unused_ham=(),
    )


def classificador(seed: int = SEED, trainable_blocks: int | None = None) -> GPTModel:
    torch.manual_seed(seed)
    model = GPTModel(TINY)
    add_classification_head(model, 2)
    freeze_for_classification(model, trainable_blocks)
    return model


TINY_FT = ClassificationConfig(
    num_epochs=6, batch_size=8, learning_rate=3e-3, weight_decay=0.0, eval_freq=10, eval_iter=None, seed=SEED
)


def treinar(cfg: ClassificationConfig = TINY_FT, trainable_blocks: int | None = None):
    torch.manual_seed(cfg.seed)
    loaders = create_classification_loaders(splits_sinteticos(), DigitTokenizer(), cfg.batch_size, pad_token_id=PAD)
    modelo = classificador(cfg.seed, trainable_blocks)
    run = finetune_classifier(cfg, loaders.train, loaders.validation, log=None, model=modelo)
    return run, loaders


# --- Dados ------------------------------------------------------------------


def test_sorteio_e_o_do_pandas() -> None:
    # Conferido contra pandas.DataFrame.sample(747, random_state=123) e
    # sample(frac=1, random_state=123) sobre 4 825 e 1 494 linhas.
    assert sample_positions(4825, 747, 123)[:6] == [3720, 3580, 4182, 3858, 4713, 3847]
    assert sample_positions(1494, 1494, 123)[:6] == [263, 627, 887, 925, 1050, 587]
    sorteio = sample_positions(100, 30, 5)
    assert len(set(sorteio)) == 30 and all(0 <= i < 100 for i in sorteio)


def test_balanceamento_junta_ham_sorteadas_e_spam_e_guarda_o_resto() -> None:
    linhas = [("ham", f"h{i}") for i in range(10)] + [("spam", f"s{i}") for i in range(3)]
    balanceado, descartado = balance_by_undersampling(linhas, seed=123)

    sorteadas = sample_positions(10, 3, 123)
    assert [e.text for e in balanceado] == [f"h{i}" for i in sorteadas] + ["s0", "s1", "s2"]
    assert [e.label for e in balanceado] == [0, 0, 0, 1, 1, 1]
    assert [e.text for e in descartado] == [f"h{i}" for i in range(10) if i not in sorteadas]
    assert {e.text for e in balanceado} | {e.text for e in descartado} == {t for _, t in linhas}


def test_divisao_trunca_como_o_livro() -> None:
    exemplos = [Example(str(i), i % 2) for i in range(1494)]
    treino, validacao, teste = random_split(exemplos)
    assert (len(treino), len(validacao), len(teste)) == (1045, 149, 300)
    assert sorted(e.text for e in treino + validacao + teste) == sorted(e.text for e in exemplos)

    for fracoes in ((0.0, 0.1), (0.7, 1.0), (0.6, 0.4)):
        try:
            random_split(exemplos, *fracoes)
        except ValueError:
            pass
        else:
            raise AssertionError(f"frações {fracoes} aceitas")


def test_dataset_completa_e_corta() -> None:
    exemplos = [Example("123", 0), Example("45", 1), Example("6789", 0)]
    completo = ClassificationDataset(exemplos, DigitTokenizer(), pad_token_id=PAD)
    assert completo.max_length == 4
    assert completo.inputs.tolist() == [[1, 2, 3, 0], [4, 5, 0, 0], [6, 7, 8, 9]]
    assert completo.labels.tolist() == [0, 1, 0]
    assert completo.lengths == [3, 2, 4] and completo.truncated == 0

    cortado = ClassificationDataset(exemplos, DigitTokenizer(), max_length=3, pad_token_id=PAD)
    assert cortado.inputs.tolist() == [[1, 2, 3], [4, 5, 0], [6, 7, 8]]
    assert cortado.truncated == 1

    entrada, rotulo = completo[1]
    assert entrada.dtype == rotulo.dtype == torch.long and rotulo.dim() == 0


def test_loaders_seguem_os_padroes_do_livro() -> None:
    loaders = create_classification_loaders(splits_sinteticos(), DigitTokenizer(), batch_size=8, pad_token_id=PAD)
    assert loaders.max_length == max(len(e.text) for e in splits_sinteticos().train)
    assert isinstance(loaders.train.sampler, RandomSampler) and loaders.train.drop_last
    for loader in (loaders.validation, loaders.test):
        assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
        assert loader.dataset.max_length == loaders.max_length
    assert len(loaders.train) == 240 // 8


# --- Modelo -----------------------------------------------------------------


def test_cabeca_nova_tem_uma_saida_por_classe() -> None:
    torch.manual_seed(SEED)
    modelo = GPTModel(TINY)
    cabeca = add_classification_head(modelo, 3)
    assert modelo.out_head is cabeca
    assert tuple(cabeca.weight.shape) == (3, TINY.emb_dim) and cabeca.bias is not None
    assert tuple(modelo(torch.randint(0, 10, (2, 5))).shape) == (2, 5, 3)
    try:
        add_classification_head(modelo, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("cabeça de 1 classe aceita")


def test_congelamento_libera_so_o_topo() -> None:
    modelo = classificador(trainable_blocks=1)
    partes = trainable_components(modelo)
    assert partes == {
        "embeddings": False,
        "bloco 0": False,
        "bloco 1": False,
        "bloco 2": True,
        "norma final": True,
        "cabeça": True,
    }
    esperado = sum(
        p.numel()
        for modulo in (modelo.trf_blocks[2], modelo.final_norm, modelo.out_head)
        for p in modulo.parameters()
    )
    assert count_trainable(modelo).trainable == esperado

    freeze_for_classification(modelo, 0, train_final_norm=False)
    assert count_trainable(modelo).trainable == 2 * TINY.emb_dim + 2

    freeze_for_classification(modelo, None)
    contagem = count_trainable(modelo)
    assert contagem.trainable == contagem.total and contagem.fraction == 1.0

    for invalido in (-1, TINY.n_layers + 1):
        try:
            freeze_for_classification(modelo, invalido)
        except ValueError:
            pass
        else:
            raise AssertionError(f"trainable_blocks={invalido} aceito")


def test_backward_nao_chega_aos_pesos_congelados() -> None:
    modelo = classificador(trainable_blocks=1)
    entradas = torch.randint(1, 10, (4, 6))
    classification_batch_loss(modelo, entradas, torch.tensor([0, 1, 0, 1])).backward()
    for nome, parametro in modelo.named_parameters():
        if parametro.requires_grad:
            assert parametro.grad is not None, nome
        else:
            assert parametro.grad is None, nome


def test_otimizador_so_recebe_os_treinaveis() -> None:
    modelo = classificador(trainable_blocks=0)
    otimizador = create_classification_optimizer(modelo, TINY_FT)
    nos_grupos = {id(p) for grupo in otimizador.param_groups for p in grupo["params"]}
    assert nos_grupos == {id(p) for p in modelo.parameters() if p.requires_grad}

    modelo.requires_grad_(False)
    try:
        create_classification_optimizer(modelo, TINY_FT)
    except ValueError:
        pass
    else:
        raise AssertionError("otimizador sem parâmetros aceito")


# --- Métricas ---------------------------------------------------------------


def test_perda_usa_so_a_posicao_escolhida() -> None:
    modelo = classificador().eval()
    entradas = torch.randint(1, 10, (4, 6))
    rotulos = torch.tensor([1, 0, 1, 1])
    with torch.no_grad():
        logits = modelo(entradas)
        for indice in (-1, 0, 2):
            esperado = F.cross_entropy(logits[:, indice, :], rotulos)
            obtido = classification_batch_loss(modelo, entradas, rotulos, token_index=indice)
            assert torch.allclose(obtido, esperado)

        # Mudar um token DEPOIS da posição 2 não mexe na perda da posição 2
        # (máscara causal), e mexe na da última.
        alterado = entradas.clone()
        alterado[:, 4] = (alterado[:, 4] % 9) + 1
        assert torch.allclose(
            classification_batch_loss(modelo, entradas, rotulos, 2),
            classification_batch_loss(modelo, alterado, rotulos, 2),
        )
        assert not torch.allclose(
            classification_batch_loss(modelo, entradas, rotulos),
            classification_batch_loss(modelo, alterado, rotulos),
        )


def test_matriz_de_confusao_e_metricas_binarias() -> None:
    rotulos = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    previstos = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    assert confusion_matrix(rotulos, previstos).tolist() == [[3, 1], [2, 4]]

    m = binary_metrics(rotulos, previstos)
    assert (m.true_negatives, m.false_positives, m.false_negatives, m.true_positives) == (3, 1, 2, 4)
    assert math.isclose(m.accuracy, 0.7)
    assert math.isclose(m.precision, 4 / 5)
    assert math.isclose(m.recall, 4 / 6)
    assert math.isclose(m.specificity, 3 / 4)
    assert math.isclose(m.f1, 2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))

    # Nenhum spam previsto: precisão indefinida, revocação 0.
    nunca = binary_metrics(rotulos, torch.zeros_like(rotulos))
    assert math.isnan(nunca.precision) and nunca.recall == 0 and math.isnan(nunca.f1)


def test_avaliar_devolve_o_modo_e_bate_com_as_previsoes() -> None:
    modelo = classificador()
    loaders = create_classification_loaders(splits_sinteticos(), DigitTokenizer(), 8, pad_token_id=PAD)
    modelo.train()
    acuracia = classification_accuracy(modelo, loaders.validation)
    perda = classification_loss(modelo, loaders.validation)
    assert modelo.training

    previsoes = predict(modelo, loaders.validation)
    assert len(previsoes.labels) == 48
    assert math.isclose(acuracia, (previsoes.predicted == previsoes.labels).float().mean().item())
    assert math.isclose(perda, previsoes.losses.mean().item(), rel_tol=1e-6)
    assert torch.allclose(previsoes.probabilities.sum(dim=-1), torch.ones(48))
    assert len(predict(modelo, loaders.validation, max_batches=2).labels) == 16


# --- Treino -----------------------------------------------------------------


def test_treino_aprende_a_tarefa() -> None:
    run, loaders = treinar()
    modelo = run.model
    antes = classification_accuracy(classificador(), loaders.test)
    depois = classification_accuracy(modelo, loaders.test)
    assert depois >= 0.9 > antes + 0.2, (antes, depois)

    h = run.history
    passos = TINY_FT.num_epochs * len(loaders.train)
    assert h.global_step == passos - 1
    assert len(h.batch_losses) == passos
    assert h.steps == list(range(0, passos, TINY_FT.eval_freq))
    assert len(h.train_accuracies) == len(h.val_accuracies) == len(h.epoch_seconds) == TINY_FT.num_epochs
    assert h.total_examples == passos * TINY_FT.batch_size
    assert h.examples_seen == [(s + 1) * TINY_FT.batch_size for s in h.steps]
    assert h.val_losses[-1] < h.val_losses[0]


def test_mesma_seed_mesmo_treino() -> None:
    cfg = replace(TINY_FT, num_epochs=2)
    a, _ = treinar(cfg)
    b, _ = treinar(cfg)
    assert a.history.batch_losses == b.history.batch_losses
    assert a.history.val_accuracies == b.history.val_accuracies


def test_congelado_nao_muda_durante_o_treino() -> None:
    cfg = replace(TINY_FT, num_epochs=1)
    torch.manual_seed(cfg.seed)
    loaders = create_classification_loaders(splits_sinteticos(), DigitTokenizer(), 8, pad_token_id=PAD)
    modelo = classificador(cfg.seed, trainable_blocks=1)
    antes = {n: p.detach().clone() for n, p in modelo.named_parameters()}
    finetune_classifier(cfg, loaders.train, loaders.validation, log=None, model=modelo)
    for nome, parametro in modelo.named_parameters():
        mudou = not torch.equal(antes[nome], parametro)
        assert mudou == parametro.requires_grad, nome


def test_classificar_texto_novo() -> None:
    run, loaders = treinar()
    classes = ("sem sete", "com sete")
    assert classify_text(run.model, DigitTokenizer(), "12345", loaders.max_length, classes, pad_token_id=PAD)[0] == "sem sete"
    classe, confianca = classify_text(run.model, DigitTokenizer(), "1734", loaders.max_length, classes, pad_token_id=PAD)
    assert classe == "com sete" and 0.5 < confianca <= 1.0
    try:
        classify_text(run.model, DigitTokenizer(), "1", TINY.context_length + 1, classes, pad_token_id=PAD)
    except ValueError:
        pass
    else:
        raise AssertionError("max_length acima do contexto aceito")


def test_salvar_e_carregar_o_classificador() -> None:
    run, loaders = treinar(replace(TINY_FT, num_epochs=1))
    entradas = next(iter(loaders.test))[0]
    with tempfile.TemporaryDirectory() as pasta:
        caminho = save_classifier(Path(pasta) / "c.pth", run.model, loaders.max_length, {"nota": "teste"})
        torch.manual_seed(3)
        carregado = load_classifier(caminho)
        depois = torch.rand(2)
    torch.manual_seed(3)
    assert torch.equal(depois, torch.rand(2)), "carregar consumiu o gerador global"

    assert carregado.max_length == loaders.max_length and carregado.extra == {"nota": "teste"}
    run.model.eval()
    with torch.no_grad():
        assert torch.equal(run.model(entradas), carregado.model(entradas))


def test_configuracao_invalida_falha_na_construcao() -> None:
    for campos in (
        {"model_name": "gpt3"},
        {"num_classes": 1},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"trainable_blocks": -1},
        {"eval_iter": 0},
        {"drop_rate": 1.0},
    ):
        try:
            ClassificationConfig(**campos)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{campos} aceito")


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
