"""Fine-tuning para classificação: o GPT-2 pré-treinado vira detector de spam (Sprint 6, capítulo 6).

    SMS Spam Collection -> balanceamento -> treino / validação / teste      (data.py)
      -> Token IDs com padding -> lotes (8, 120) e rótulos (8,)
    GPT-2 pré-treinado (src/pretrained/) -> cabeça de 2 classes -> congelamento  (model.py)
      -> laço de treino com a cross-entropy na última posição                (trainer.py)
      -> acurácia, matriz de confusão, precisão, revocação, F1             (metrics.py)
      -> classify_text: uma mensagem nova -> "spam" / "not spam"

- config.py -- ClassificationConfig e BOOK_CLASSIFICATION_CONFIG (o capítulo 6).
- data.py -- download, balanceamento por subamostragem, divisão 70/10/20,
  ClassificationDataset (padding) e os DataLoaders.
- model.py -- a cabeça nova, o congelamento das camadas, salvar e carregar.
- metrics.py -- perda e acurácia numa posição da sequência, previsões,
  matriz de confusão, métricas binárias, classificação de um texto.
- trainer.py -- o laço (train_classifier) e o caminho inteiro na ordem do
  livro (build_classifier, finetune_classifier).

Correspondência com os nomes do livro:

    livro (capítulo 6)               projeto
    ------------------------------   ------------------------------------
    download_and_unzip_spam_data     load_sms_spam
    create_balanced_dataset          balance_by_undersampling
    random_split                     random_split
    SpamDataset                      ClassificationDataset
    model.out_head = Linear(768, 2)  add_classification_head
    requires_grad = False / True     freeze_for_classification
    calc_accuracy_loader             classification_accuracy
    calc_loss_batch (6.6)            classification_batch_loss
    calc_loss_loader (6.6)           classification_loss
    evaluate_model                   evaluate_classifier
    train_classifier_simple          train_classifier
    classify_review                  classify_text
    torch.save(model.state_dict())   save_classifier

O pacote usa `model`, `pretrained` e `dataset`. O laço de pré-treino da Sprint
5 (src/training/) não é reaproveitado diretamente porque a perda muda de
lugar (uma posição em vez de todas) e a métrica do fim da época também; a
estrutura do laço é a mesma, linha a linha.
"""

from .config import BOOK_CLASSIFICATION_CONFIG, ClassificationConfig
from .data import (
    CLASS_NAMES,
    LABEL_IDS,
    PAD_TOKEN_ID,
    SPAM_SEED,
    ClassificationDataset,
    ClassificationLoaders,
    Example,
    SpamSplits,
    balance_by_undersampling,
    create_classification_loaders,
    examples_loader,
    load_sms_spam,
    prepare_spam_splits,
    random_split,
    sample_positions,
)
from .metrics import (
    LAST_TOKEN,
    BinaryMetrics,
    Predictions,
    binary_metrics,
    classification_accuracy,
    classification_batch_loss,
    classification_logits,
    classification_loss,
    classify_text,
    confusion_matrix,
    encode_for_classification,
    evaluate_classifier,
    predict,
)
from .model import (
    LoadedClassifier,
    ParameterCount,
    add_classification_head,
    count_trainable,
    freeze_for_classification,
    load_classifier,
    save_classifier,
    trainable_components,
)
from .trainer import (
    ClassificationHistory,
    ClassifierRun,
    build_classifier,
    create_classification_optimizer,
    finetune_classifier,
    train_classifier,
)

__all__ = [
    "BOOK_CLASSIFICATION_CONFIG",
    "BinaryMetrics",
    "CLASS_NAMES",
    "ClassificationConfig",
    "ClassificationDataset",
    "ClassificationHistory",
    "ClassificationLoaders",
    "ClassifierRun",
    "Example",
    "LABEL_IDS",
    "LAST_TOKEN",
    "LoadedClassifier",
    "PAD_TOKEN_ID",
    "ParameterCount",
    "Predictions",
    "SPAM_SEED",
    "SpamSplits",
    "add_classification_head",
    "balance_by_undersampling",
    "binary_metrics",
    "build_classifier",
    "classification_accuracy",
    "classification_batch_loss",
    "classification_logits",
    "classification_loss",
    "classify_text",
    "confusion_matrix",
    "count_trainable",
    "create_classification_loaders",
    "create_classification_optimizer",
    "encode_for_classification",
    "evaluate_classifier",
    "examples_loader",
    "finetune_classifier",
    "freeze_for_classification",
    "load_classifier",
    "load_sms_spam",
    "predict",
    "prepare_spam_splits",
    "random_split",
    "sample_positions",
    "save_classifier",
    "train_classifier",
    "trainable_components",
]
