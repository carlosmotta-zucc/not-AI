"""Testes do fine-tuning por instruções (Sprint 6, capítulo 7).

O que fica protegido aqui, sem download:

- Dados: o formato Alpaca com e sem input (os textos das p. 209-210); a
  divisão sem embaralhar, com o teste antes da validação; o prompt tokenizado
  é o começo exato do texto tokenizado (é o que a máscara pressupõe), e um
  texto que quebraria isso é recusado.
- Collate: o lote de brinquedo do livro (p. 215-221) sai igual; o corte em
  allowed_max_length; a máscara da instrução ignora exatamente as posições
  que preveem tokens do prompt; os loaders têm os padrões do livro.
- Perda: a do loader é a média simples das perdas dos lotes (a do livro), e
  difere da ponderada da Sprint 5 quando os lotes têm tamanhos e -100
  diferentes -- a armadilha que o gancho evaluator resolve.
- Respostas: a extração corta no primeiro <|endoftext|> e tira o
  cabeçalho; a geração para no eos ou no limite, e registra qual dos dois.
- Treino: um GPT minúsculo, com um tokenizador de bytes, aprende o formato;
  o histórico usa a régua do livro; a máscara só muda os alvos.
- Métricas: acerto exato, F1 de palavras e ROUGE-L conferidos à mão; o juiz,
  com uma consulta falsa no lugar do Ollama; Ollama fora do ar dá False.
- Salvar e carregar: o modelo volta com os mesmos logits, a configuração e o
  histórico.

Os números do livro (contagens, lotes, perdas iniciais do GPT-2 medium,
resposta antes do ajuste) estão em tests/test_book_checkpoints_ch7.py.

Uso:
    python tests/test_instruction.py
    pytest tests/
"""

import math
import socket
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.instruction import (  # noqa: E402
    BOOK_INSTRUCTION_CONFIG,
    IGNORE_INDEX,
    InstructionConfig,
    InstructionDataset,
    InstructionExample,
    InstructionSplits,
    create_instruction_loaders,
    exact_match,
    extract_response,
    finetune_instruction,
    format_input,
    format_response,
    generate_response,
    generate_test_responses,
    instruction_collate,
    instruction_loader_loss,
    judge_prompt,
    judge_responses,
    load_instruction_model,
    load_responses,
    longest_common_subsequence,
    normalize_words,
    ollama_available,
    parse_score,
    rouge_l,
    save_instruction_model,
    save_responses,
    score_responses,
    split_instruction_data,
    word_overlap,
)
from src.model import GPTConfig, GPTModel  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import loader_loss  # noqa: E402

SEED = 42
PAD = 0  # no tokenizador de bytes, o byte 0 faz o papel do <|endoftext|>

# Vocabulário de 256 bytes; contexto que cabe o prompt Alpaca inteiro.
TINY = GPTConfig(vocab_size=256, context_length=256, emb_dim=32, n_heads=2, n_layers=2, drop_rate=0.0, qkv_bias=True)


class ByteTokenizer:
    """Um byte, um token: o formato Alpaca inteiro sem precisar do BPE."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def entradas_sinteticas(quantidade: int, seed: int) -> list[dict]:
    """Tarefa determinística: inverter três letras ("abc" -> "cba")."""
    gerador = torch.Generator().manual_seed(seed)
    entradas = []
    for _ in range(quantidade):
        letras = "".join(chr(ord("a") + int(i)) for i in torch.randint(0, 6, (3,), generator=gerador))
        entradas.append({"instruction": "Reverse the letters.", "input": letras, "output": letras[::-1]})
    return entradas


def splits_sinteticos() -> InstructionSplits:
    return InstructionSplits(
        train=tuple(entradas_sinteticas(48, 1)),
        validation=tuple(entradas_sinteticas(8, 2)),
        test=tuple(entradas_sinteticas(8, 3)),
    )


def modelo(seed: int = SEED) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(TINY)


TINY_FT = InstructionConfig(
    model_name="gpt2-small",  # não é usado: o modelo vem pronto
    batch_size=4,
    num_epochs=3,
    learning_rate=3e-3,
    weight_decay=0.0,
    eval_freq=5,  # 3 épocas x 12 lotes = 36 passos: o último (35) é avaliado
    eval_iter=None,
    seed=SEED,
    sample_tokens=0,
)


def treinar(cfg: InstructionConfig = TINY_FT):
    loaders = create_instruction_loaders(
        splits_sinteticos(), ByteTokenizer(), cfg.batch_size, mask_prompt=cfg.mask_prompt, pad_token_id=PAD
    )
    run = finetune_instruction(cfg, loaders, ByteTokenizer(), start_context="", log=None, model=modelo())
    return run, loaders


# --- Dados ------------------------------------------------------------------


def test_formato_alpaca_com_e_sem_input() -> None:
    # p. 209-210: data[50] tem input; data[999] não tem, e a seção some.
    com_input = {
        "instruction": "Identify the correct spelling of the following word.",
        "input": "Ocassion",
        "output": "The correct spelling is 'Occasion.'",
    }
    sem_input = {
        "instruction": "What is an antonym of 'complicated'?",
        "input": "",
        "output": "An antonym of 'complicated' is 'simple'.",
    }
    preambulo = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    )
    assert format_input(com_input) + format_response(com_input) == (
        preambulo + "\n\n### Instruction:\nIdentify the correct spelling of the following word."
        "\n\n### Input:\nOcassion\n\n### Response:\nThe correct spelling is 'Occasion.'"
    )
    assert format_input(sem_input) + format_response(sem_input) == (
        preambulo + "\n\n### Instruction:\nWhat is an antonym of 'complicated'?"
        "\n\n### Response:\nAn antonym of 'complicated' is 'simple'."
    )


def test_divisao_segue_o_livro() -> None:
    dados = [{"instruction": str(i), "input": "", "output": ""} for i in range(1100)]
    splits = split_instruction_data(dados)

    assert splits.sizes() == {"train": 935, "validation": 55, "test": 110}
    # Sem embaralhar, e o teste vem logo depois do treino.
    assert [int(e["instruction"]) for e in splits.train] == list(range(935))
    assert [int(e["instruction"]) for e in splits.test] == list(range(935, 1045))
    assert [int(e["instruction"]) for e in splits.validation] == list(range(1045, 1100))

    for treino, teste in ((0.0, 0.1), (0.85, 0.15), (0.9, 0.2)):
        try:
            split_instruction_data(dados, treino, teste)
        except ValueError:
            continue
        raise AssertionError(f"frações {treino}, {teste} aceitas")


def test_prompt_e_o_comeco_exato_dos_tokens() -> None:
    tokenizer = BPETokenizer()
    entradas = [
        {"instruction": "Convert the active sentence to passive: 'The chef cooks the meal every day.'",
         "input": "", "output": "The meal is cooked by the chef every day."},
        {"instruction": "Translate to German.", "input": "Good morning!", "output": "Guten Morgen!"},
        {"instruction": "Name the author of ‘Pride and Prejudice.’", "input": "", "output": "Jane Austen."},
        {"instruction": "Add 2 and 3.", "input": "2 + 3", "output": "5"},
    ]
    dataset = InstructionDataset(entradas, tokenizer)

    for entrada, exemplo in zip(entradas, dataset):
        prompt = tokenizer.encode(format_input(entrada))
        assert exemplo.prompt_length == len(prompt)
        assert exemplo.token_ids[: len(prompt)] == prompt
        assert exemplo.token_ids == tokenizer.encode(format_input(entrada) + format_response(entrada))


def test_prompt_que_nao_e_prefixo_e_recusado() -> None:
    # Quebra de linha no fim do input: o BPE junta esse "\n" com o "\n\n" da
    # resposta num token só, e o prompt sozinho deixa de ser o começo do texto
    # inteiro. Nenhuma das 1 100 entradas do livro termina em espaço em branco;
    # se terminasse, a máscara ficaria deslocada de um token.
    entrada = {"instruction": "Repeat.", "input": "abc\n", "output": "abc"}
    try:
        InstructionDataset([entrada], BPETokenizer())
    except ValueError:
        pass
    else:
        raise AssertionError("prompt que não é prefixo foi aceito")

    try:
        InstructionDataset([], BPETokenizer())
    except ValueError:
        pass
    else:
        raise AssertionError("conjunto vazio aceito")


# --- Collate ----------------------------------------------------------------


def test_collate_do_lote_de_brinquedo_do_livro() -> None:
    # p. 215-221: três listas de tamanhos 5, 2 e 3.
    entradas, alvos = instruction_collate([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])

    assert entradas.tolist() == [
        [0, 1, 2, 3, 4],
        [5, 6, 50256, 50256, 50256],
        [7, 8, 9, 50256, 50256],
    ]
    assert alvos.tolist() == [
        [1, 2, 3, 4, 50256],
        [6, 50256, -100, -100, -100],
        [8, 9, 50256, -100, -100],
    ]
    assert entradas.dtype == alvos.dtype == torch.long


def test_collate_corta_no_tamanho_permitido() -> None:
    entradas, alvos = instruction_collate([[0, 1, 2, 3, 4], [5, 6]], allowed_max_length=3)
    assert entradas.tolist() == [[0, 1, 2], [5, 6, 50256]]
    assert alvos.tolist() == [[1, 2, 3], [6, 50256, -100]]


def test_mascara_ignora_so_o_que_preve_o_prompt() -> None:
    # 4 tokens de prompt (10..13) e 2 de resposta (14, 15).
    exemplo = InstructionExample([10, 11, 12, 13, 14, 15], prompt_length=4)
    _, sem_mascara = instruction_collate([exemplo], pad_token_id=PAD)
    _, com_mascara = instruction_collate([exemplo], pad_token_id=PAD, mask_prompt=True)

    assert sem_mascara.tolist() == [[11, 12, 13, 14, 15, PAD]]
    # As posições 0..2 preveem 11, 12, 13 (prompt); a 3 prevê o 14, que é resposta.
    assert com_mascara.tolist() == [[-100, -100, -100, 14, 15, PAD]]


def test_collate_recusa_lote_vazio_e_mascara_sem_prompt() -> None:
    for lote, opcoes in (([], {}), ([[1, 2]], {"mask_prompt": True})):
        try:
            instruction_collate(lote, **opcoes)
        except ValueError:
            continue
        raise AssertionError(f"aceito: {lote} {opcoes}")


def test_loaders_seguem_os_padroes_do_livro() -> None:
    loaders = create_instruction_loaders(splits_sinteticos(), ByteTokenizer(), batch_size=4, pad_token_id=PAD)

    assert isinstance(loaders.train.sampler, RandomSampler) and loaders.train.drop_last
    for loader in (loaders.validation, loaders.test):
        assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
    assert len(loaders.train) == 12 and len(loaders.validation) == 2

    entradas, alvos = next(iter(loaders.validation))
    assert entradas.shape == alvos.shape and entradas.shape[0] == 4
    # Cada linha tem exatamente um alvo PAD que conta: o fim da resposta.
    assert ((alvos == PAD).sum(dim=1) == 1).all()


def test_mascara_muda_so_os_alvos() -> None:
    torch.manual_seed(SEED)
    normal = create_instruction_loaders(splits_sinteticos(), ByteTokenizer(), 4, pad_token_id=PAD)
    mascarado = create_instruction_loaders(splits_sinteticos(), ByteTokenizer(), 4, mask_prompt=True, pad_token_id=PAD)

    (e1, a1), (e2, a2) = next(iter(normal.validation)), next(iter(mascarado.validation))
    assert torch.equal(e1, e2)
    validos = a2 != IGNORE_INDEX
    # Onde a máscara deixou contar, o alvo é o mesmo; ela só acrescenta -100.
    assert torch.equal(a1[validos], a2[validos])
    assert (a2 == IGNORE_INDEX).sum() > (a1 == IGNORE_INDEX).sum()
    # O que sobra é a resposta: "\n\n### Response:\n" + 3 letras + o fim.
    resposta = len(format_response(splits_sinteticos().validation[0]))
    assert validos[0].sum().item() == resposta + 1


# --- Perda ------------------------------------------------------------------


def _loader_com_lotes_desiguais() -> DataLoader:
    lotes = [
        InstructionExample(list(range(1, 30)), 5),
        InstructionExample(list(range(1, 6)), 2),
        InstructionExample(list(range(40, 50)), 3),
        InstructionExample(list(range(60, 62)), 1),
    ]
    collate = lambda lote: instruction_collate(lote, pad_token_id=PAD)  # noqa: E731
    return DataLoader(lotes, batch_size=2, shuffle=False, collate_fn=collate)


def test_perda_do_loader_e_a_media_simples_dos_lotes() -> None:
    rede = modelo()
    loader = _loader_com_lotes_desiguais()

    esperado = []
    with torch.no_grad():
        for entradas, alvos in loader:
            logits = rede(entradas)
            esperado.append(F.cross_entropy(logits.flatten(0, 1), alvos.flatten(), ignore_index=-100).item())
    media_simples = sum(esperado) / len(esperado)

    assert math.isclose(instruction_loader_loss(rede, loader), media_simples, rel_tol=1e-6)
    assert math.isclose(instruction_loader_loss(rede, loader, max_batches=1), esperado[0], rel_tol=1e-6)
    # A da Sprint 5 pondera por numel(), -100 incluídos: outro número.
    assert not math.isclose(loader_loss(rede, loader), media_simples, rel_tol=1e-3)


def test_perda_do_loader_devolve_o_modo_e_recusa_max_batches_invalido() -> None:
    rede = modelo()
    rede.train()
    instruction_loader_loss(rede, _loader_com_lotes_desiguais())
    assert rede.training

    vazio = DataLoader([], batch_size=2, collate_fn=lambda lote: lote)
    assert math.isnan(instruction_loader_loss(rede, vazio))
    try:
        instruction_loader_loss(rede, _loader_com_lotes_desiguais(), max_batches=0)
    except ValueError:
        pass
    else:
        raise AssertionError("max_batches=0 aceito")


# --- Respostas ----------------------------------------------------------------


def test_extracao_corta_no_eos_e_tira_o_cabecalho() -> None:
    tokenizer = ByteTokenizer()
    prompt = tokenizer.encode("PROMPT")
    gerado = tokenizer.encode("\n\n### Response:\nThe meal is cooked.") + [PAD] + tokenizer.encode("lixo")

    resposta = extract_response(prompt + gerado, len(prompt), tokenizer, eos_id=PAD)
    assert resposta.text == "The meal is cooked."
    assert resposta.stopped
    assert resposta.new_tokens == len(tokenizer.encode("\n\n### Response:\nThe meal is cooked."))

    crua = extract_response(prompt + gerado, len(prompt), tokenizer, eos_id=PAD, strip_marker=False)
    assert crua.text == "### Response:\nThe meal is cooked."


class _SempreO(nn.Module):
    """Modelo falso que sempre prevê o mesmo token."""

    def __init__(self, token: int) -> None:
        super().__init__()
        self.token = token
        self.context_length = 512
        self.peso = nn.Parameter(torch.zeros(1))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(*ids.shape, 256)
        logits[..., self.token] = 1.0
        return logits


def test_geracao_para_no_eos_ou_no_limite() -> None:
    entrada = {"instruction": "Say nothing.", "input": "", "output": ""}
    tokenizer = ByteTokenizer()

    para = generate_response(_SempreO(PAD), tokenizer, entrada, max_new_tokens=20, eos_id=PAD)
    assert para == ("", True, 0)

    nao_para = generate_response(_SempreO(ord("x")), tokenizer, entrada, max_new_tokens=20, eos_id=PAD)
    assert nao_para == ("x" * 20, False, 20)

    respostas = generate_test_responses(_SempreO(PAD), tokenizer, [entrada, entrada], 5, eos_id=PAD)
    assert respostas[0]["model_response"] == "" and respostas[0]["model_response_stopped"] is True
    assert "model_response" not in entrada  # a entrada original não é tocada


def test_respostas_vao_e_voltam_em_json() -> None:
    respostas = [{"instruction": "Name ‘X’.", "input": "", "output": "Ação", "model_response": "Ação."}]
    with tempfile.TemporaryDirectory() as pasta:
        caminho = save_responses(Path(pasta) / "sub" / "r.json", respostas)
        assert load_responses(caminho) == respostas
        assert "Ação" in caminho.read_text(encoding="utf-8")


# --- Treino -----------------------------------------------------------------


def test_treino_aprende_o_formato_com_a_regua_do_livro() -> None:
    run, loaders = treinar()
    historico = run.history

    passos = TINY_FT.num_epochs * len(loaders.train)
    assert historico.global_step == passos - 1
    assert historico.steps == list(range(0, passos, TINY_FT.eval_freq))
    # A perda cai muito: o preâmbulo e os cabeçalhos são sempre os mesmos.
    assert historico.val_losses[-1] < historico.val_losses[0] / 3
    # A régua do histórico é a do livro (média simples), não a da Sprint 5.
    assert math.isclose(
        historico.val_losses[-1], instruction_loader_loss(run.model, loaders.validation), rel_tol=1e-5
    )
    assert run.seconds > 0


def test_treino_e_reprodutivel() -> None:
    primeiro, _ = treinar(replace(TINY_FT, num_epochs=1))
    segundo, _ = treinar(replace(TINY_FT, num_epochs=1))
    assert primeiro.history.batch_losses == segundo.history.batch_losses


def test_treino_com_mascara_roda_e_muda_a_perda() -> None:
    normal, _ = treinar(replace(TINY_FT, num_epochs=1))
    mascarado, _ = treinar(replace(TINY_FT, num_epochs=1, mask_prompt=True))
    # Mesmos dados e mesma seed; a perda do primeiro lote já é outra, porque
    # cobre só a resposta.
    assert normal.history.batch_losses[0] != mascarado.history.batch_losses[0]


# --- Métricas ---------------------------------------------------------------


def test_normalizacao_e_acerto_exato() -> None:
    assert normalize_words("The author of ‘Pride and Prejudice’ is Jane Austen.") == [
        "author", "of", "pride", "and", "prejudice", "is", "jane", "austen",
    ]
    assert exact_match("Jane Austen", "jane austen.")
    assert exact_match("The cat.", "a cat")  # artigos e pontuação não contam
    assert not exact_match("The author is Jane Austen.", "Jane Austen.")


def test_sobreposicao_de_palavras_e_rouge_l_a_mao() -> None:
    resposta = "The meal is prepared every day by the chef."
    referencia = "The meal is cooked by the chef every day."
    # 7 palavras normalizadas de cada lado, 6 em comum.
    assert all(math.isclose(v, 6 / 7) for v in word_overlap(resposta, referencia))
    # Maior subsequência comum: 4 palavras ("meal is by chef").
    assert all(math.isclose(v, 4 / 7) for v in rouge_l(resposta, referencia))

    prolixa = word_overlap("The author of ‘Pride and Prejudice’ is Jane Austen.", "Jane Austen.")
    assert prolixa.recall == 1.0 and math.isclose(prolixa.precision, 2 / 8) and math.isclose(prolixa.f1, 0.4)

    # Repetição só conta até o que a referência tem.
    assert math.isclose(word_overlap("yes yes yes", "yes").precision, 1 / 3)
    assert word_overlap("", "") == (1.0, 1.0, 1.0)
    assert word_overlap("", "x") == (0.0, 0.0, 0.0)
    assert longest_common_subsequence("abcbdab", "bdcaba") == 4


def test_resumo_das_respostas() -> None:
    respostas = [
        {"output": "Jane Austen.", "model_response": "Jane Austen.", "model_response_stopped": True},
        {"output": "Paris.", "model_response": "London.", "model_response_stopped": False},
    ]
    por_resposta, resumo = score_responses(respostas)

    assert [r.exact for r in por_resposta] == [True, False]
    assert resumo.count == 2
    assert resumo.exact_match == 0.5 and resumo.f1 == 0.5 and resumo.stopped == 0.5
    assert resumo.mean_words == 1.5 and resumo.mean_reference_words == 1.5

    sem_registro = [{"output": "a b", "model_response": "a b"}]
    assert math.isnan(score_responses(sem_registro)[1].stopped)


def test_juiz_com_consulta_falsa() -> None:
    entrada = {"instruction": "Name the capital of France.", "input": "", "output": "Paris.",
               "model_response": "The capital of France is Paris."}
    prompt = judge_prompt(entrada)
    assert prompt == (
        f"Given the input `{format_input(entrada)}` and correct output `Paris.`, "
        "score the model response `The capital of France is Paris.` on a scale from 0 to 100, "
        "where 100 is the best score. Respond with the integer number only."
    )

    respostas = iter(["90", "I'd rate it 40.", " 70\n"])
    vistos = []

    def consulta(texto: str, modelo_juiz: str) -> str:
        vistos.append(modelo_juiz)
        return next(respostas)

    resultado = judge_responses([entrada] * 3, model="phi3", query=consulta)
    assert resultado.scores == [90, None, 70]
    assert resultado.valid == [90, 70] and resultado.mean == 80
    assert vistos == ["phi3"] * 3


def test_leitura_da_nota() -> None:
    assert parse_score("85") == 85
    assert parse_score(" 0 \n") == 0
    assert parse_score("100") == 100
    for texto in ("150", "-5", "85.5", "Score: 85", ""):
        assert parse_score(texto) is None, texto


def test_ollama_fora_do_ar() -> None:
    # Uma porta que acabou de ser liberada: conexão recusada, sem esperar timeout.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        porta = s.getsockname()[1]
    assert not ollama_available(f"http://127.0.0.1:{porta}")


# --- Salvar, carregar, configurar --------------------------------------------


def test_salvar_e_carregar_o_modelo() -> None:
    run, _ = treinar(replace(TINY_FT, num_epochs=1))
    entrada = torch.tensor([[1, 2, 3, 4]])
    with tempfile.TemporaryDirectory() as pasta:
        caminho = save_instruction_model(Path(pasta) / "m.pth", run.model, TINY_FT, run.history, {"minutos": 0.1})
        estado = torch.get_rng_state()
        carregado = load_instruction_model(caminho)
        assert torch.equal(torch.get_rng_state(), estado)

        assert not carregado.model.training
        with torch.no_grad():
            assert torch.equal(carregado.model(entrada), run.model.eval()(entrada))
        assert carregado.config == TINY_FT
        assert carregado.history.batch_losses == run.history.batch_losses
        assert carregado.extra == {"minutos": 0.1}

        outro = Path(pasta) / "outro.pth"
        torch.save({"format_version": 99}, outro)
        try:
            load_instruction_model(outro)
        except ValueError:
            pass
        else:
            raise AssertionError("arquivo de outro formato aceito")


def test_configuracao_do_livro_e_validacao() -> None:
    assert BOOK_INSTRUCTION_CONFIG.model_name == "gpt2-medium"
    assert (BOOK_INSTRUCTION_CONFIG.num_epochs, BOOK_INSTRUCTION_CONFIG.learning_rate) == (2, 5e-5)
    assert (BOOK_INSTRUCTION_CONFIG.eval_freq, BOOK_INSTRUCTION_CONFIG.eval_iter) == (5, 5)
    assert not BOOK_INSTRUCTION_CONFIG.mask_prompt

    for campos in (
        {"model_name": "gpt3"},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"weight_decay": -0.1},
        {"eval_iter": 0},
        {"allowed_max_length": 0},
        {"response_tokens": 0},
        {"num_epochs": -1},
        {"drop_rate": 1.0},
    ):
        try:
            InstructionConfig(**campos)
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
