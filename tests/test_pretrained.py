"""Testes do carregamento de pesos pré-treinados (Sprint 6, seção 5.5).

O que fica protegido aqui, sem download:

- Formato safetensors: gravar e ler devolve os mesmos tensores (vários tipos,
  tensor vazio, metadados); o cabeçalho é alinhado a 8 bytes; arquivo
  truncado ou com intervalo de bytes errado é recusado.
- Tabela de correspondência: cobre cada parâmetro do GPTModel exatamente uma
  vez, com e sem weight tying, para qualquer número de blocos.
- Ida e volta: exportar um modelo para o formato da OpenAI e carregar num
  modelo novo dá os mesmos pesos e os mesmos logits.
- Convenções: Q, K e V saem dos três terços do c_attn, na ordem; as matrizes
  chegam transpostas; a cabeça recebe a tabela de tokens.
- Recusas: shape que não bate, tensor sem destino, tensor ausente, bias de
  Q/K/V num modelo sem bias, número de blocos diferente.
- A máscara causal do arquivo (h.<i>.attn.bias) é ignorada, e carregar não
  consome o gerador global.

Que os pesos carregados são os da OpenAI -- e não só uma cópia coerente com
a tabela -- é o que tests/test_book_checkpoints_ch6.py confere, com os valores
e o texto impressos no livro.

Uso:
    python tests/test_pretrained.py
    pytest tests/
"""

import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import GPT2_CONFIGS, GPTConfig, GPTModel  # noqa: E402
from src.pretrained import (  # noqa: E402
    IGNORED_SUFFIXES,
    SafetensorsFile,
    count_blocks,
    download_gpt2,
    export_gpt2_weights,
    gpt2_weight_map,
    load_gpt2_from_file,
    load_gpt2_weights,
    pretrained_config,
    read_safetensors,
    save_safetensors,
)

# Um GPT-2 em miniatura: mesma estrutura, números pequenos. emb_dim 12 e 3
# cabeças dão head_dim 4; vocabulário 50 e contexto 16.
TINY = GPTConfig(
    vocab_size=50,
    context_length=16,
    emb_dim=12,
    n_heads=3,
    n_layers=2,
    qkv_bias=True,
)


def modelo(seed: int, cfg: GPTConfig = TINY) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel(cfg).eval()


def arquivo_da_openai(pasta: str, origem: GPTModel, mascara: bool = True) -> Path:
    """Exporta `origem` no formato da OpenAI, com a máscara causal que o arquivo real traz."""
    pesos = export_gpt2_weights(origem)
    if mascara:
        n = origem.cfg.context_length
        for i in range(origem.cfg.n_layers):
            pesos[f"h.{i}.attn.bias"] = torch.tril(torch.ones(n, n)).view(1, 1, n, n)
    return save_safetensors(pesos, Path(pasta) / "model.safetensors", {"format": "pt"})


# --- safetensors ------------------------------------------------------------


def test_safetensors_ida_e_volta() -> None:
    tensores = {
        "f32": torch.randn(3, 4),
        "f16": torch.randn(5).half(),
        "i64": torch.arange(6).reshape(2, 3),
        "bool": torch.tensor([True, False, True]),
        "vazio": torch.empty(0, 7),
        "escalar": torch.tensor(2.5),
    }
    with tempfile.TemporaryDirectory() as pasta:
        caminho = save_safetensors(tensores, Path(pasta) / "t.safetensors", {"autor": "teste"})
        lidos = read_safetensors(caminho)
        with SafetensorsFile(caminho) as arquivo:
            assert arquivo.metadata == {"autor": "teste"}
            assert arquivo.shape("i64") == (2, 3)
            assert arquivo.dtype("f16") == torch.float16
            assert arquivo.numel("vazio") == 0
            assert len(arquivo) == len(tensores)

        cabecalho = struct.unpack("<Q", caminho.read_bytes()[:8])[0]
        assert cabecalho % 8 == 0

    assert lidos.keys() == tensores.keys()
    for nome, tensor in tensores.items():
        assert lidos[nome].dtype == tensor.dtype, nome
        assert torch.equal(lidos[nome], tensor), nome


def test_safetensors_recusa_arquivo_truncado() -> None:
    with tempfile.TemporaryDirectory() as pasta:
        caminho = save_safetensors({"x": torch.randn(10)}, Path(pasta) / "t.safetensors")
        dados = caminho.read_bytes()
        caminho.write_bytes(dados[:-8])
        try:
            SafetensorsFile(caminho)
        except ValueError as erro:
            assert "fora do arquivo" in str(erro)
        else:
            raise AssertionError("arquivo truncado foi aceito")

        caminho.write_bytes(dados[:5])
        try:
            SafetensorsFile(caminho)
        except ValueError:
            pass
        else:
            raise AssertionError("arquivo sem cabeçalho foi aceito")


# --- Tabela de correspondência ----------------------------------------------


def test_tabela_cobre_cada_parametro_uma_vez() -> None:
    for n_layers in (0, 1, 2, 5):
        for tie in (False, True):
            cfg = replace(TINY, n_layers=n_layers, tie_weights=tie)
            nomes = {nome for nome, _ in GPTModel(cfg).named_parameters()}
            tabela = gpt2_weight_map(n_layers, tie_weights=tie)
            destinos = [linha.target for linha in tabela]

            assert len(destinos) == len(set(destinos)), "parâmetro com duas origens"
            assert set(destinos) == nomes, (n_layers, tie)
            assert len(tabela) == 4 + 16 * n_layers + (0 if tie else 1)


def test_tabela_do_gpt2_small_tem_os_tensores_do_arquivo() -> None:
    # Os 148 pesos do GPT-2 small (sem as 12 máscaras): 4 + 12 x 12.
    origens = {linha.source for linha in gpt2_weight_map(12)}
    assert len(origens) == 4 + 12 * 12
    assert count_blocks(dict.fromkeys(origens)) == 12


def test_exportar_e_carregar_e_a_identidade() -> None:
    origem = modelo(1)
    # No formato da OpenAI a cabeça não existe: ela é a tabela de tokens. A
    # ida e volta só é a identidade para um modelo em que isso já vale -- como
    # qualquer GPT-2 carregado.
    with torch.no_grad():
        origem.out_head.weight.copy_(origem.embedding.token_embedding.weight)
    destino = modelo(2)
    entrada = torch.randint(0, TINY.vocab_size, (2, 7))
    assert not torch.allclose(origem(entrada), destino(entrada))

    with tempfile.TemporaryDirectory() as pasta:
        with SafetensorsFile(arquivo_da_openai(pasta, origem)) as arquivo:
            relatorio = load_gpt2_weights(destino, arquivo)

    for nome, tensor in origem.state_dict().items():
        assert torch.equal(tensor, destino.state_dict()[nome]), nome
    assert torch.equal(origem(entrada), destino(entrada))

    assert relatorio.parameters_loaded == destino.parameter_count()
    assert set(relatorio.ignored_sources) == {"h.0.attn.bias", "h.1.attn.bias"}
    # A cabeça é cópia da tabela de tokens: lida do arquivo uma vez só.
    assert relatorio.source_values == destino.parameter_count() - destino.out_head.weight.numel()


def test_qkv_saem_dos_tres_tercos_e_as_matrizes_chegam_transpostas() -> None:
    destino = modelo(0)
    pesos = export_gpt2_weights(modelo(3))
    d = TINY.emb_dim
    # c_attn com três blocos reconhecíveis: Q = 1, K = 2, V = 3 (mais um ruído
    # por coluna, para a transposição fazer diferença).
    ruido = torch.arange(d * 3 * d, dtype=torch.float32).reshape(d, 3 * d) / 1000
    pesos["h.0.attn.c_attn.weight"] = torch.cat(
        [torch.full((d, d), 1.0), torch.full((d, d), 2.0), torch.full((d, d), 3.0)], dim=1
    ) + ruido
    pesos["h.0.attn.c_attn.bias"] = torch.cat([torch.full((d,), v) for v in (10.0, 20.0, 30.0)])

    load_gpt2_weights(destino, pesos)
    atencao = destino.trf_blocks[0].att
    c_attn = pesos["h.0.attn.c_attn.weight"]
    for parte, projecao in enumerate((atencao.W_query, atencao.W_key, atencao.W_value)):
        assert torch.equal(projecao.weight, c_attn[:, parte * d : (parte + 1) * d].T)
        assert torch.all(projecao.bias == 10.0 * (parte + 1))

    assert torch.equal(destino.trf_blocks[1].ff.layers[0].weight, pesos["h.1.mlp.c_fc.weight"].T)
    assert torch.equal(destino.trf_blocks[1].att.out_proj.weight, pesos["h.1.attn.c_proj.weight"].T)
    assert torch.equal(destino.trf_blocks[1].norm2.scale, pesos["h.1.ln_2.weight"])
    assert torch.equal(destino.final_norm.shift, pesos["ln_f.bias"])
    assert torch.equal(destino.out_head.weight, pesos["wte.weight"])


def test_weight_tying_carrega_a_tabela_uma_vez() -> None:
    cfg = replace(TINY, tie_weights=True)
    origem, destino = modelo(4, cfg), modelo(5, cfg)
    relatorio = load_gpt2_weights(destino, export_gpt2_weights(origem))
    assert destino.out_head.weight is destino.embedding.token_embedding.weight
    assert torch.equal(destino.out_head.weight, origem.embedding.token_embedding.weight)
    assert relatorio.parameters_loaded == destino.parameter_count()


# --- Recusas ----------------------------------------------------------------


def espera_erro(funcao, trecho: str) -> None:
    try:
        funcao()
    except ValueError as erro:
        assert trecho in str(erro), str(erro)
    else:
        raise AssertionError(f"esperava ValueError com {trecho!r}")


def test_recusa_shape_que_nao_bate() -> None:
    pesos = export_gpt2_weights(modelo(1))
    pesos["h.1.mlp.c_fc.weight"] = pesos["h.1.mlp.c_fc.weight"][:, :-1]
    espera_erro(lambda: load_gpt2_weights(modelo(2), pesos), "h.1.mlp.c_fc.weight")


def test_recusa_tensor_sem_destino_e_tensor_ausente() -> None:
    pesos = export_gpt2_weights(modelo(1))
    espera_erro(lambda: load_gpt2_weights(modelo(2), {**pesos, "lm_head.weight": pesos["wte.weight"]}), "sem destino")

    incompleto = dict(pesos)
    del incompleto["h.0.ln_1.bias"]
    espera_erro(lambda: load_gpt2_weights(modelo(2), incompleto), "h.0.ln_1.bias")


def test_recusa_arquitetura_incompativel() -> None:
    pesos = export_gpt2_weights(modelo(1))
    espera_erro(lambda: load_gpt2_weights(modelo(2, replace(TINY, qkv_bias=False)), pesos), "qkv_bias")
    espera_erro(lambda: load_gpt2_weights(modelo(2, replace(TINY, n_layers=3)), pesos), "n_layers")
    espera_erro(lambda: load_gpt2_weights(modelo(2, replace(TINY, context_length=8)), pesos), "context_length")


def test_mascara_causal_e_ignorada() -> None:
    assert ".attn.bias" in IGNORED_SUFFIXES
    pesos = export_gpt2_weights(modelo(1))
    pesos["h.0.attn.masked_bias"] = torch.tensor(-1e4)
    relatorio = load_gpt2_weights(modelo(2), pesos)
    assert relatorio.ignored_sources == ("h.0.attn.masked_bias",)


def test_carregar_do_arquivo_nao_consome_o_gerador() -> None:
    with tempfile.TemporaryDirectory() as pasta:
        caminho = arquivo_da_openai(pasta, modelo(1))
        torch.manual_seed(7)
        carregado = load_gpt2_from_file(caminho, TINY)
        depois = torch.rand(3)

    torch.manual_seed(7)
    assert torch.equal(depois, torch.rand(3))
    assert not carregado.training


# --- Configuração e download ------------------------------------------------


def test_pretrained_config_muda_so_contexto_bias_e_dropout() -> None:
    for nome, base in GPT2_CONFIGS.items():
        cfg = pretrained_config(nome, drop_rate=0.25)
        assert (cfg.context_length, cfg.qkv_bias, cfg.drop_rate) == (1024, True, 0.25)
        assert replace(cfg, qkv_bias=False, drop_rate=base.drop_rate) == base
    espera_erro(lambda: pretrained_config("gpt3"), "desconhecido")


def test_download_recusa_nome_desconhecido_sem_rede() -> None:
    espera_erro(lambda: download_gpt2("gpt2-tiny"), "desconhecido")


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
