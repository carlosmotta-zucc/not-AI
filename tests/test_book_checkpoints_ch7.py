"""Checkpoints do livro, capítulo 7: fine-tuning por instruções.

A mesma ideia de tests/test_book_checkpoints_ch6.py: cada teste refaz um
exemplo do livro com o código de src/ e compara com o valor impresso, guardado
em tests/book_reference.py com a página.

O que fica protegido aqui:

- 7.2: as 1 100 entradas, os exemplos impressos, o formato Alpaca e a divisão.
- 7.3: o lote de brinquedo com e sem os -100, e a cross-entropy que ignora o
  alvo -100.
- 7.4: os shapes dos lotes de treino com seed 123 -- só batem se o padding
  for por lote e o embaralhamento for o do livro.
- 7.5: o GPT-2 medium antes do ajuste cria a seção de resposta, mas repete a
  frase em vez de passá-la para a voz passiva.
- 7.6: as perdas iniciais com a média simples dos lotes (calc_loss_loader).
  Elas foram impressas com 16 algarismos numa GPU A100; em CPU batem até a
  quinta casa (a diferença medida é ~1,3e-5), e a tolerância é 5e-5. A média
  ponderada da Sprint 5 erra já na terceira casa: o teste também confere isso,
  porque é o motivo do gancho evaluator no train_model.

O fine-tuning completo (log, amostras de época, respostas do teste) leva
cerca de uma hora em CPU e fica em experimentos/sprint06/livro_instrucoes.py.

Na primeira execução, os pesos do GPT-2 medium (1,4 GB) e o dataset (200 kB)
são baixados para checkpoints/ e data/. Depois disso leva uns 2 minutos e
~2,5 GB de RAM; cada teste monta o seu modelo, para só um existir por vez.

Uso:
    python tests/test_book_checkpoints_ch7.py
    pytest tests/
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation import generate, text_to_token_ids, token_ids_to_text  # noqa: E402
from src.instruction import (  # noqa: E402
    create_instruction_loaders,
    format_input,
    format_response,
    instruction_collate,
    instruction_loader_loss,
    load_instruction_data,
    prepare_instruction_splits,
    split_instruction_data,
)
from src.pretrained import load_pretrained_gpt2  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import loader_loss  # noqa: E402
from tests import book_reference as livro  # noqa: E402

# Perdas impressas com 4 casas (p. 221-222) e com 16 algarismos, mas em GPU (p. 230).
CE_PRINT_TOLERANCE = 5e-5
GPU_CPU_TOLERANCE = 5e-5
LOSS_PRINT_TOLERANCE = 5e-4


def espacos_normalizados(texto: str) -> str:
    """O texto como o PDF o mostra: sequências de espaço em branco viram um espaço."""
    return " ".join(texto.split())


def loaders_do_capitulo():
    torch.manual_seed(livro.BOOK_SEED)
    return create_instruction_loaders(
        prepare_instruction_splits(),
        BPETokenizer(),
        livro.INSTRUCTION_BATCH_SIZE,
        livro.INSTRUCTION_ALLOWED_MAX_LENGTH,
    )


def test_7_2_conjunto_de_dados() -> None:
    dados = load_instruction_data()
    assert len(dados) == livro.INSTRUCTION_ENTRIES
    for indice, entrada in livro.INSTRUCTION_EXAMPLES.items():
        assert dados[indice] == entrada
        assert format_input(entrada) + format_response(entrada) == livro.ALPACA_FORMATTED[indice]
    assert split_instruction_data(dados).sizes() == livro.INSTRUCTION_SPLIT_SIZES


def test_7_3_lote_de_brinquedo() -> None:
    entradas, alvos = instruction_collate(list(livro.TOY_BATCH))
    assert entradas.tolist() == livro.TOY_INPUTS
    assert alvos.tolist() == livro.TOY_TARGETS
    # O rascunho da p. 218, antes dos -100: trocar o padding "por ele mesmo".
    _, rascunho = instruction_collate(list(livro.TOY_BATCH), ignore_index=50256)
    assert rascunho.tolist() == livro.TOY_TARGETS_DRAFT


def test_7_3_cross_entropy_ignora_menos_cem() -> None:
    perda_1 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_1), torch.tensor(livro.CE_TARGETS_1))
    perda_2 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_2), torch.tensor(livro.CE_TARGETS_2))
    perda_3 = F.cross_entropy(torch.tensor(livro.CE_LOGITS_2), torch.tensor(livro.CE_TARGETS_3))
    assert abs(perda_1.item() - livro.CE_LOSS_1) < CE_PRINT_TOLERANCE
    assert abs(perda_2.item() - livro.CE_LOSS_2) < CE_PRINT_TOLERANCE
    assert torch.equal(perda_1, perda_3)


def test_7_4_shapes_dos_lotes_de_treino() -> None:
    shapes = [tuple(entradas.shape) for entradas, _ in loaders_do_capitulo().train]
    assert shapes[: len(livro.FIRST_TRAIN_BATCH_SHAPES)] == livro.FIRST_TRAIN_BATCH_SHAPES
    assert shapes[-len(livro.LAST_TRAIN_BATCH_SHAPES):] == livro.LAST_TRAIN_BATCH_SHAPES


def test_7_5_medium_antes_do_ajuste_nao_segue_a_instrucao() -> None:
    validacao_0 = prepare_instruction_splits().validation[0]
    assert validacao_0["instruction"] == livro.VAL_0_INSTRUCTION

    modelo = load_pretrained_gpt2(livro.INSTRUCTION_MODEL)
    tokenizer = BPETokenizer()
    prompt = format_input(validacao_0)
    torch.manual_seed(livro.BOOK_SEED)
    ids = generate(modelo, text_to_token_ids(prompt, tokenizer), livro.PRE_FT_NEW_TOKENS, eos_id=50256)
    # A p. 228 fatia o texto e tira só os espaços das pontas.
    resposta = token_ids_to_text(ids, tokenizer)[len(prompt):].strip()
    assert espacos_normalizados(resposta) == espacos_normalizados(livro.PRE_FT_RESPONSE)


def test_7_6_perdas_iniciais_com_a_media_do_livro() -> None:
    loaders = loaders_do_capitulo()
    modelo = load_pretrained_gpt2(livro.INSTRUCTION_MODEL)
    lotes = livro.INSTRUCTION_INITIAL_LOSS_BATCHES

    torch.manual_seed(livro.BOOK_SEED)
    treino = instruction_loader_loss(modelo, loaders.train, lotes)
    validacao = instruction_loader_loss(modelo, loaders.validation, lotes)
    assert abs(treino - livro.INSTRUCTION_INITIAL_LOSSES["train"]) < GPU_CPU_TOLERANCE, treino
    assert abs(validacao - livro.INSTRUCTION_INITIAL_LOSSES["validation"]) < GPU_CPU_TOLERANCE, validacao

    # A régua da Sprint 5 (ponderada por numel, -100 incluídos) não reproduz o
    # livro nem na terceira casa. A validação não é embaralhada: mesmos lotes.
    ponderada = loader_loss(modelo, loaders.validation, lotes)
    assert abs(ponderada - livro.INSTRUCTION_INITIAL_LOSSES["validation"]) > LOSS_PRINT_TOLERANCE, ponderada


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
