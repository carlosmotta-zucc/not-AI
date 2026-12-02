"""Fine-tuning por instruções: o GPT-2 pré-treinado aprende a responder pedidos (Sprint 6, capítulo 7).

    instruction-data.json -> 935 treino / 55 validação / 110 teste           (data.py)
      -> formato Alpaca -> Token IDs -> lotes com padding por lote e -100 nos alvos
    GPT-2 medium pré-treinado (src/pretrained/), nenhuma camada congelada
      -> o laço de treino da Sprint 5, com a perda média do livro         (trainer.py)
      -> respostas geradas para o teste, cortadas no <|endoftext|>        (responses.py)
      -> métricas locais (acerto exato, F1, ROUGE-L) e o juiz opcional    (evaluation.py)

- config.py -- InstructionConfig e BOOK_INSTRUCTION_CONFIG (o capítulo 7).
- data.py -- download, divisão, format_input, InstructionDataset, o collate
  (com a máscara da instrução do exercício 7.2) e os DataLoaders.
- trainer.py -- instruction_loader_loss (a média das médias do livro) e
  finetune_instruction, que chama o train_model da Sprint 5.
- responses.py -- gerar e extrair as respostas; gravar e ler o JSON.
- evaluation.py -- métricas de sobreposição de palavras e o juiz do Ollama.
- model.py -- salvar e carregar o modelo ajustado.

Correspondência com os nomes do livro:

    livro (capítulo 7)                   projeto
    ----------------------------------   ------------------------------------------
    download_and_load_file               load_instruction_data
    format_input                         format_input
    train / test / val_data              split_instruction_data
    InstructionDataset                   InstructionDataset
    custom_collate_fn                    instruction_collate
    calc_loss_loader                     instruction_loader_loss
    train_model_simple                   train_model (Sprint 5, evaluator=evaluate_instruction)
    listing 7.9 (respostas do teste)     generate_test_responses
    instruction-data-with-response.json  save_responses / load_responses
    query_model                          query_ollama
    generate_model_scores                judge_responses
    torch.save(model.state_dict())       save_instruction_model

Diferente do capítulo 6, nada na arquitetura muda: a cabeça continua a de
50 257 saídas, e o laço é o do pré-treino. O pacote usa `model`, `pretrained`,
`generation`, `training` e `dataset`; nenhum pacote anterior depende dele.
"""

from .config import BOOK_INSTRUCTION_CONFIG, InstructionConfig
from .data import (
    END_OF_TEXT_ID,
    IGNORE_INDEX,
    INPUT_HEADER,
    INSTRUCTION_HEADER,
    PROMPT_PREAMBLE,
    RESPONSE_HEADER,
    Entry,
    InstructionDataset,
    InstructionExample,
    InstructionLoaders,
    InstructionSplits,
    create_instruction_loaders,
    format_input,
    format_response,
    instruction_collate,
    load_instruction_data,
    prepare_instruction_splits,
    split_instruction_data,
)
from .evaluation import (
    JUDGE_MODEL,
    OLLAMA_URL,
    JudgeResult,
    OverlapScores,
    ResponseScore,
    ResponseSummary,
    exact_match,
    judge_prompt,
    judge_responses,
    longest_common_subsequence,
    normalize_words,
    ollama_available,
    ollama_models,
    parse_score,
    query_ollama,
    rouge_l,
    score_response,
    score_responses,
    word_overlap,
)
from .model import LoadedInstructionModel, load_instruction_model, save_instruction_model
from .responses import (
    RESPONSE_KEY,
    ModelResponse,
    extract_response,
    generate_response,
    generate_test_responses,
    load_responses,
    save_responses,
)
from .trainer import (
    InstructionRun,
    create_instruction_optimizer,
    evaluate_instruction,
    finetune_instruction,
    instruction_loader_loss,
)

__all__ = [
    "BOOK_INSTRUCTION_CONFIG",
    "END_OF_TEXT_ID",
    "Entry",
    "IGNORE_INDEX",
    "INPUT_HEADER",
    "INSTRUCTION_HEADER",
    "InstructionConfig",
    "InstructionDataset",
    "InstructionExample",
    "InstructionLoaders",
    "InstructionRun",
    "InstructionSplits",
    "JUDGE_MODEL",
    "JudgeResult",
    "LoadedInstructionModel",
    "ModelResponse",
    "OLLAMA_URL",
    "OverlapScores",
    "PROMPT_PREAMBLE",
    "RESPONSE_HEADER",
    "RESPONSE_KEY",
    "ResponseScore",
    "ResponseSummary",
    "create_instruction_loaders",
    "create_instruction_optimizer",
    "evaluate_instruction",
    "exact_match",
    "extract_response",
    "finetune_instruction",
    "format_input",
    "format_response",
    "generate_response",
    "generate_test_responses",
    "instruction_collate",
    "instruction_loader_loss",
    "judge_prompt",
    "judge_responses",
    "load_instruction_data",
    "load_instruction_model",
    "load_responses",
    "longest_common_subsequence",
    "normalize_words",
    "ollama_available",
    "ollama_models",
    "parse_score",
    "prepare_instruction_splits",
    "query_ollama",
    "rouge_l",
    "save_instruction_model",
    "save_responses",
    "score_response",
    "score_responses",
    "split_instruction_data",
    "word_overlap",
]
