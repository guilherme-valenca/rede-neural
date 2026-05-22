# Modelos exportados

## `imdb_keras_text_classifier.pkl`

Modelo gerado pelo notebook `notebook/classificacao-texto-keras-tensorflow.ipynb`.
Ele segue o fluxo do tutorial original e foi treinado apenas na base IMDB em inglês.

## `review_recommendation_bilingual.pkl`

Modelo gerado pelo script `scripts/train_review_classifier.py`.
Ele combina:

- IMDB em inglês, com alvo negativo/positivo;
- B2W em português, com alvo `recommend_to_a_friend` (`No`/`Yes`).

Este é o modelo padrão usado por `scripts/classify_review.py` e aceita avaliações em português ou inglês.
