# Classificação de reviews com Keras

Este repositório reúne experimentos de classificação binária de reviews usando Keras/TensorFlow.

O fluxo começou com o tutorial de classificação de texto do TensorFlow usando IMDB e depois evoluiu para um script de treino que combina:

- IMDB em inglês, com alvo negativo/positivo;
- B2W Reviews01 em português, com alvo `recommend_to_a_friend` (`No`/`Yes`).

## Estrutura

```text
notebook/
  classificacao-texto-keras-tensorflow.ipynb
  word2vec-neuronio-imdb.ipynb

scripts/
  train_review_classifier.py
  classify_review.py

models/
  imdb_keras_text_classifier.pkl
  review_recommendation_bilingual.pkl
  README.md

```

## Notebooks

`notebook/classificacao-texto-keras-tensorflow.ipynb`

Notebook principal, baseado no tutorial oficial do TensorFlow/Keras para classificação de reviews IMDB. Ele treina um modelo simples com `Embedding`, `GlobalAveragePooling1D` e camadas densas.

`notebook/word2vec-neuronio-imdb.ipynb`

Experimento adicional motivado pela discussão sobre Word2Vec e neurônios. Ele transforma cada review em uma média de vetores Word2Vec e passa esse vetor por um classificador neural mínimo.

## Scripts

`scripts/train_review_classifier.py`

Treina o modelo bilíngue atual. Ele usa IMDB e B2W, adapta uma camada `TextVectorization`, treina um modelo Keras e exporta um `.pkl`.

Uso:

```bash
python3 scripts/train_review_classifier.py
```

Por padrão, o script lê `B2W-Reviews01.csv` diretamente da URL raw do GitHub a cada treino. Se quiser usar uma cópia local ou outra URL, passe `--b2w-csv`.

```bash
python3 scripts/train_review_classifier.py --b2w-csv caminho/para/B2W-Reviews01.csv
```

`scripts/classify_review.py`

Classifica uma nova avaliação em português ou inglês usando o modelo bilíngue por padrão.

Texto direto:

```bash
python3 scripts/classify_review.py --text "Produto excelente, recomendo muito"
```

Arquivo `.txt`:

```bash
python3 scripts/classify_review.py caminho/para/review.txt
```

Modo interativo:

```bash
python3 scripts/classify_review.py
```

## Modelos

`models/imdb_keras_text_classifier.pkl`

Modelo gerado pelo notebook principal. Ele é específico do experimento IMDB em inglês.

`models/review_recommendation_bilingual.pkl`

Modelo gerado por `scripts/train_review_classifier.py`. Este é o modelo padrão usado pelo CLI e aceita textos em português e inglês.

## Resultado do modelo bilíngue

Última execução registrada:

```text
Teste combinado:
accuracy: 0.9074
macro F1: 0.8943

B2W:
accuracy: 0.9149

IMDB:
accuracy: 0.8875
```

## Observações

O arquivo `.pkl` é adequado para este exercício local, mas não deve ser carregado de fontes desconhecidas. Para distribuição ou produção, seria melhor usar formatos próprios do Keras/TensorFlow e um pipeline de inferência versionado.
