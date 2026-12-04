# GalaxIA

Clasificador de galaxias con una red convolucional en PyTorch. Es nuestra práctica de redes neuronales: con fotos reales de telescopio de Galaxy10 DECaLS, la red aprende a distinguir 6 tipos de galaxias.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enrickq/GalaxIA-practica/blob/main/Galaxy10_Colab_40_epocas.ipynb)

## Resultados

Probamos tres configuraciones de la misma red durante 40 épocas:

| Modelo | Filtros | Learning rate | Mejor época | Validación |
|---|---:|---:|---:|---:|
| 1 | 16 | 0,001 | 40 | 80,9 % |
| 2 | 16 | 0,0001 | 38 | 67,8 % |
| 3 | 32 | 0,001 | 35 | 80,9 % |

El mejor por validación es el modelo 1. En el conjunto de prueba, 1.931 imágenes que no se usan ni para entrenar ni para elegir, acierta el **79,5 %**. Al azar sería un 16,7 %.

<p align="center"><img src="figuras/curvas_modelo1.png" width="820" alt="Accuracy y pérdida del modelo 1"></p>

Lo más importante que hemos sacado:

1. Los modelos 1 y 3 empatan en validación (80,94 % y 80,89 %, una sola imagen de diferencia). Doblar los filtros no mejora nada, así que nos quedamos con la red más pequeña.
2. Con learning rate 0,0001 la red aprende demasiado despacio: en 40 épocas se queda en el 67,8 %.
3. Las gráficas dicen cuándo parar. El modelo 1 todavía mejoraba en la época 40. El 3 tiene su mejor validación en la época 35 y después empieza a sobreajustar.
4. En una primera prueba con 10 épocas parecía mejor el modelo 3 y la prueba se quedaba en el 73,4 %. Con 40 épocas sube 6 puntos y cambia la conclusión: con pocas épocas no se pueden comparar configuraciones.
5. La entropía cruzada calculada a mano da lo mismo que `nn.CrossEntropyLoss`.

## Qué pide la práctica y dónde está

| Lo que pide el enunciado | Dónde está |
|---|---|
| Dataset de 4 a 7 clases, con al menos 20 imágenes de entrenamiento y 5 de validación por clase | 6 clases de Galaxy10 DECaLS, con 9.009 imágenes de entrenamiento, 1.931 de validación y 1.931 de prueba |
| Ver cómo evoluciona el accuracy de entrenamiento y de validación con el diccionario `history` | Gráficas de accuracy y pérdida de cada modelo, con la mejor época marcada |
| Data augmentation en el conjunto de entrenamiento | Volteos y giros aleatorios (`RandomHorizontalFlip`, `RandomVerticalFlip` y `RandomRotation(180)`) |
| Probar varias configuraciones de hiperparámetros y quedarse con la mejor | 3 configuraciones (16 o 32 filtros, learning rate 0,001 o 0,0001) y una tabla comparativa |
| Explicar cómo y por qué funciona la entropía cruzada | Al final del cuaderno: teoría, cálculo a mano frente a `nn.CrossEntropyLoss` y comparación con el error cuadrático |

## Datos

Usamos [Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html): 17.736 fotos de 256 × 256 píxeles del DESI Legacy Imaging Surveys, clasificadas en 10 clases por los voluntarios de [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo). La primera celda descarga el archivo oficial de [Zenodo](https://zenodo.org/records/10845026) (2,7 GB) y comprueba con su md5 que ha bajado entero.

Nos quedamos con 6 clases, 12.871 imágenes en total:

| Clase | Etiqueta en Galaxy10 | Etiqueta en el cuaderno |
|---|---:|---:|
| En fusión | 1 | 0 |
| Elíptica redonda | 2 | 1 |
| Espiral barrada | 5 | 2 |
| Espiral cerrada sin barra | 6 | 3 |
| Espiral abierta sin barra | 7 | 4 |
| De canto con bulbo | 9 | 5 |

Las repartimos al azar en un 70 % para entrenar, un 15 % para validación y un 15 % para prueba, con la misma proporción de cada clase en los tres conjuntos (`train_test_split` con `stratify`).

Cada imagen se reduce a 64 × 64 píxeles y se normaliza entre −1 y 1. En entrenamiento, además, se voltea y se gira al azar en cada época: una galaxia no tiene arriba ni abajo, así que son imágenes nuevas igual de válidas.

## La red y el entrenamiento

- Dos capas convolucionales de 5 × 5, cada una con ReLU y max pooling de 2 × 2 (64 → 32 → 16 píxeles). La primera tiene 16 o 32 filtros y la segunda el doble.
- Una capa densa de 120 neuronas y la de salida, con 6 números (logits). No lleva softmax porque `nn.CrossEntropyLoss` la aplica por dentro.
- Adam, `nn.CrossEntropyLoss`, lotes de 64 y 40 épocas, con la misma semilla en las tres configuraciones.
- En cada época se mide la validación. Los pesos de la mejor época se guardan con `copy.deepcopy(model.state_dict())` y son los que se usan al final.

## Cuándo parar de entrenar

<p align="center"><img src="figuras/curvas_modelo3.png" width="820" alt="Accuracy y pérdida del modelo 3"></p>

En el modelo 3 la mejor validación llega en la época 35 (80,9 %), la línea gris. Después el entrenamiento sigue subiendo hasta el 82,8 %, pero la validación ya no mejora y acaba en el 79,5 %, y su pérdida sube en las últimas épocas (de 0,535 a 0,569). Es el principio del sobreajuste: la red empieza a aprenderse las imágenes de entrenamiento en lugar de generalizar. En el modelo 1, en cambio, las dos curvas suben juntas hasta el final.

## La entropía cruzada

La red da 6 números y la softmax los convierte en probabilidades que suman 1. La entropía cruzada de cada imagen es menos el logaritmo de la probabilidad que la red le da a la clase correcta:

$$\text{CE} = -\frac{1}{m}\sum_{i=1}^{m}\log \hat{y}_{i,c^*}$$

- Castiga mucho los errores seguros: $-\log p$ crece sin límite cuando $p \to 0$, mientras que el error cuadrático tiene un tope.
- Su gradiente respecto a los logits es $\hat{y} - y$, el error de la predicción, y no se desvanece. Con el error cuadrático pasa por la derivada de la softmax, que casi se anula cuando la red está muy segura aunque se equivoque.

En el cuaderno la calculamos a mano con una imagen de prueba de cada clase y da lo mismo que `nn.CrossEntropyLoss` (0,3972 de media). La red está muy segura en cuatro clases y duda en las dos espirales sin barra, que son las que más se parecen.

<p align="center"><img src="figuras/entropia_cruzada.png" width="620" alt="Entropía cruzada y error cuadrático según la probabilidad de la clase correcta"></p>

## Cómo ejecutarlo

En Google Colab: se abre con el botón de arriba, se activa la GPU (Entorno de ejecución → Cambiar tipo de entorno de ejecución) y se ejecutan todas las celdas. La primera descarga los 2,7 GB de Galaxy10, que puede tardar un rato. Después, las tres configuraciones tardan unos 40 minutos en una GPU T4.

## Créditos

- Galaxy10 DECaLS: H. Leung y J. Bovy, [astroNN](https://github.com/henrysky/astroNN). Imágenes del [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) y etiquetas de [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414) (Walmsley et al. 2022).
- Práctica hecha en grupo.
