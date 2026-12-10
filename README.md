# GalaxIA

Clasificador de galaxias con redes neuronales en PyTorch. Es nuestra práctica de redes neuronales: con fotos reales de telescopio de Galaxy10 DECaLS, la red aprende a distinguir 6 tipos de galaxias. Probamos seis redes convolucionales propias y transfer learning con VGG16.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enrickq/GalaxIA-practica/blob/main/GalaxIA.ipynb)

<p align="center"><img src="figuras/ejemplos.png" width="860" alt="Dos galaxias de cada una de las seis clases"></p>

## Resultados

Nuestras redes se entrenan 40 épocas, cambiando una sola cosa cada vez. VGG16 se entrena primero congelada y después con dos tipos de fine-tuning:

| Modelo | Qué cambia | Parámetros que entrena | Mejor época | Validación |
|---|---|---:|---:|---:|
| 1 · Red de partida | 2 capas convolucionales, 16 filtros, 120 neuronas, ReLU y learning rate 0,001 | 997.934 | 37 | 82,4 % |
| 2 · Learning rate 0,0001 | Learning rate 10 veces más pequeño | 997.934 | 38 | 69,3 % |
| 3 · 32 filtros | El doble de filtros | 2.020.622 | 40 | 83,0 % |
| 4 · 3 capas convolucionales | Una capa convolucional más | 557.678 | 35 | 84,5 % |
| 5 · 256 neuronas | Más neuronas en la capa densa | 2.112.998 | 39 | 82,6 % |
| 6 · Sigmoide | Sigmoide en lugar de ReLU | 997.934 | 40 | 74,7 % |
| 7 · VGG16 congelada | Transfer learning: solo se entrena nuestra parte fully connected (10 épocas) | 132.870 | 4 | 56,7 % |
| 8 · VGG16 + fine-tuning | Último bloque descongelado, learning rate 0,00001 (10 épocas) | 7.212.294 | 10 | 73,0 % |
| 9 · VGG16 + fine-tuning de dos bloques | Dos últimos bloques descongelados, learning rate 0,0001 (20 épocas) | 13.112.070 | 15 | **86,6 %** |

El mejor es el modelo 9. En el conjunto de prueba, 1.931 imágenes que no se usan ni para entrenar ni para elegir, acierta el **86,4 %**. Al azar sería un 16,7 %.

<p align="center"><img src="figuras/validacion_todos.png" width="760" alt="Accuracy de validación de los nueve modelos por época"></p>

Lo más importante que hemos sacado:

1. El transfer learning da el mejor modelo, pero solo cuando dejamos que VGG16 se adapte a las galaxias. Congelada se queda en el 56,7 %, y con el fine-tuning de los apuntes, en el 73,0 %. Las fotos de ImageNet se parecen poco a una galaxia, y con 9.009 imágenes de entrenamiento una red propia ya aprende bien: en los apuntes se dice que el transfer learning se usa sobre todo cuando hay pocas imágenes.
2. Entre nuestras redes, lo que más mejora es añadir una capa convolucional (84,5 %), y además con menos parámetros que la red de partida.
3. Recortar el centro de la foto, donde está la galaxia, mejora todos los modelos: sin recorte, la red de partida se quedaba en el 79,9 %.
4. El learning rate importa mucho: con 0,0001 la red aprende demasiado despacio para 40 épocas.
5. ReLU funciona mejor que la sigmoide (82,4 % frente a 74,7 %), que aprende más despacio por el desvanecimiento del gradiente.
6. Las gráficas dicen cuándo parar: el mejor modelo empieza a sobreajustar en las últimas épocas.
7. Los fallos se concentran en las espirales, que se diferencian por detalles pequeños.

## Qué pide la práctica y dónde está

| Lo que pide el enunciado | Dónde está |
|---|---|
| Dataset de 4 a 7 clases, con al menos 20 imágenes de entrenamiento y 5 de validación por clase | 6 clases de Galaxy10 DECaLS, con 9.009 imágenes de entrenamiento, 1.931 de validación y 1.931 de prueba |
| Ver cómo evoluciona el accuracy de entrenamiento y de validación con el diccionario `history` | Gráficas de accuracy y pérdida de los nueve modelos, con la mejor época marcada (sección 7) |
| Data augmentation en el conjunto de entrenamiento | Volteos y giros aleatorios con `RandomHorizontalFlip`, `RandomVerticalFlip` y `RandomRotation(180)` (sección 3) |
| Probar varias configuraciones de hiperparámetros y quedarse con la mejor | Nueve modelos que cambian el learning rate, los filtros, las capas, las neuronas, la activación y la parte de VGG16 que se entrena (secciones 5, 6 y 8) |
| Explicar cómo y por qué funciona la entropía cruzada | Sección 11: teoría, cálculo a mano frente a `nn.CrossEntropyLoss` y comparación con el error cuadrático |

Además, el cuaderno incluye transfer learning con VGG16 (sección 6), una matriz de confusión (sección 9) y el mejor modelo guardado con `torch.save` y cargado de nuevo (sección 10).

## Datos

Usamos [Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html): 17.736 fotos de 256 × 256 píxeles del DESI Legacy Imaging Surveys, clasificadas en 10 clases por los voluntarios de [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo). El cuaderno descarga el archivo oficial de [Zenodo](https://zenodo.org/records/10845026) (2,7 GB) y se queda con 6 clases:

| Clase | Etiqueta en Galaxy10 | Imágenes |
|---|---:|---:|
| En fusión | 1 | 1.853 |
| Elíptica redonda | 2 | 2.645 |
| Espiral barrada | 5 | 2.043 |
| Espiral cerrada (sin barra) | 6 | 1.829 |
| Espiral abierta (sin barra) | 7 | 2.628 |
| De canto con bulbo | 9 | 1.873 |

Las repartimos al azar en un 70 % para entrenar, un 15 % para validación y un 15 % para prueba, con la misma proporción de cada clase en los tres conjuntos (`train_test_split` con `stratify`).

Como la galaxia está en el centro de la foto, nos quedamos con los 180 × 180 píxeles centrales para que ocupe más imagen. Después se reducen una sola vez: a 64 × 64 para nuestras redes y a 128 × 128 para VGG16. En entrenamiento, además, se voltean y se giran al azar en cada época: una galaxia no tiene arriba ni abajo, así que son imágenes nuevas igual de válidas.

## Nuestras redes

- Capas convolucionales de 5 × 5, cada una con su función de activación y un max pooling de 2 × 2 que deja la imagen a la mitad. Cada capa tiene el doble de filtros que la anterior.
- Una capa densa y la de salida, con 6 números (logits). No lleva softmax porque `nn.CrossEntropyLoss` la aplica por dentro.
- Adam, `nn.CrossEntropyLoss`, lotes de 64 y 40 épocas, con la misma semilla en todos los modelos.
- En cada época se mide la validación. Los pesos de la mejor época se guardan con `copy.deepcopy(model.state_dict())` y son los que se usan al final.

## Transfer learning con VGG16

Como en los apuntes (clase 9), cogemos la parte convolutiva de VGG16 (`features`), que ya aprendió a sacar bordes, texturas y formas con millones de fotos de ImageNet. Congelamos sus pesos con `requires_grad = False` y le ponemos nuestra propia parte fully connected: Global Average Pooling, una capa de 256 neuronas y la salida de 6. Solo se entrena esa parte final.

Después viene el fine-tuning: descongelamos los últimos bloques convolucionales y seguimos entrenando con un learning rate pequeño, para que se adapten a las galaxias sin perder lo que ya sabían. Con el último bloque (`features[24:]`), 0,00001 y 10 épocas, como en los apuntes, llega al 73,0 %. Con los dos últimos (`features[17:]`), 0,0001 y 20 épocas llega al 86,6 %, el mejor resultado. VGG16 usa las imágenes a 128 × 128, normalizadas con la media y la desviación de ImageNet.

## Cuándo parar de entrenar

En cada modelo miramos la pérdida y el accuracy de entrenamiento (azul) y de validación (naranja):

- La pérdida tiene que ir bajando; cuando se aplana, la red ya no aprende más.
- La validación suele quedarse un poco por debajo del entrenamiento.
- Si el entrenamiento sigue mejorando pero la validación empeora, hay sobreajuste y la red pierde capacidad de generalización. Hay que cortar en la cima de la validación, que es la línea gris.
- Si la validación va muy por encima del entrenamiento durante muchas épocas, la red todavía puede mejorar mucho. Pasa con la sigmoide, el modelo que aprende más despacio.

<p align="center"><img src="figuras/curvas_modelo9.png" width="820" alt="Accuracy y pérdida del mejor modelo"></p>

En el mejor modelo, hasta la época 12 las dos pérdidas bajan. Después el entrenamiento sigue mejorando hasta el 89,7 %, pero la validación se queda en torno al 86 % y su pérdida vuelve a subir (de 0,373 a 0,426). Es el comienzo del sobreajuste, y por eso nos quedamos con los pesos de la época 15. En las primeras épocas pasa lo contrario, la validación va por encima del entrenamiento: el accuracy de entrenamiento se mide con imágenes giradas y volteadas, que son más difíciles, y como media de la época mientras los pesos todavía cambian.

## El mejor modelo

<p align="center"><img src="figuras/matriz_confusion.png" width="520" alt="Matriz de confusión del mejor modelo con el conjunto de prueba"></p>

Acierta 1.668 de las 1.931 imágenes de prueba. Las galaxias de canto y las elípticas redondas son las más fáciles, con un 96 % y un 94 % de aciertos. Donde más falla es entre las espirales: confunde 88 veces las cerradas con las abiertas, en un sentido o en otro, y 37 barradas las toma por abiertas.

Los pesos están en `modelos/mejor_modelo.pth`. Para cargarlos hace falta la función `crear_vgg16` del cuaderno:

```python
model = crear_vgg16()
model.load_state_dict(torch.load('modelos/mejor_modelo.pth', map_location='cpu'))
model.eval()
```

## La entropía cruzada

La red da 6 números y la softmax los convierte en probabilidades que suman 1. La entropía cruzada de cada imagen es menos el logaritmo de la probabilidad que la red le da a la clase correcta:

$$\text{CE} = -\frac{1}{m}\sum_{i=1}^{m}\log \hat{y}_{i,c^*}$$

- Castiga mucho los errores seguros: $-\log p$ crece sin límite cuando $p \to 0$, mientras que el error cuadrático tiene un tope.
- Su gradiente respecto a los logits es $\hat{y} - y$, el error de la predicción, y no se desvanece. Con el error cuadrático pasa por la derivada de la softmax, que casi se anula cuando la red está muy segura aunque se equivoque.

En el cuaderno la calculamos a mano con una imagen de prueba de cada clase y da lo mismo que `nn.CrossEntropyLoss` (0,2492 de media).

<p align="center"><img src="figuras/entropia_cruzada.png" width="620" alt="Entropía cruzada y error cuadrático según la probabilidad de la clase correcta"></p>

## Cómo ejecutarlo

En Google Colab: se abre con el botón de arriba, se activa la GPU (Entorno de ejecución → Cambiar tipo de entorno de ejecución) y se ejecutan todas las celdas. La primera descarga los 2,7 GB de Galaxy10 en un par de minutos, y el cuaderno entero tarda unos 50 minutos en una GPU T4.

## Estructura

```
GalaxIA-practica/
├── GalaxIA.ipynb            el cuaderno de la práctica, ya ejecutado en Colab
├── modelos/
│   └── mejor_modelo.pth     pesos del mejor modelo (VGG16 con fine-tuning)
├── figuras/                 las gráficas de este README, sacadas del cuaderno
└── requirements.txt
```

## Créditos

- Galaxy10 DECaLS: H. Leung y J. Bovy, [astroNN](https://github.com/henrysky/astroNN). Imágenes del [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) y etiquetas de [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414) (Walmsley et al. 2022).
- VGG16: K. Simonyan y A. Zisserman (2014), pesos de ImageNet de `torchvision.models`.
- Práctica hecha en grupo.
