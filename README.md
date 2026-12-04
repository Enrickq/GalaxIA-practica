# GalaxIA

Clasificador de galaxias con redes convolucionales en PyTorch. Es nuestra práctica de redes neuronales: con fotos reales de telescopio de Galaxy10 DECaLS, la red aprende a distinguir 6 tipos de galaxias.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enrickq/GalaxIA-practica/blob/main/GalaxIA.ipynb)

<p align="center"><img src="figuras/ejemplos.png" width="860" alt="Dos galaxias de cada una de las seis clases"></p>

## Resultados

Probamos seis modelos, cambiando una sola cosa cada vez, y entrenamos cada uno 40 épocas:

| Modelo | Qué cambia | Mejor época | Validación |
|---|---|---:|---:|
| 1 · Red de partida | 2 capas convolucionales, 16 filtros, 120 neuronas, ReLU y learning rate 0,001 | 33 | 79,0 % |
| 2 · Learning rate 0,0001 | Learning rate 10 veces más pequeño | 40 | 67,5 % |
| 3 · 32 filtros | El doble de filtros | 39 | 81,8 % |
| 4 · 3 capas convolucionales | Una capa convolucional más | 39 | **82,9 %** |
| 5 · 256 neuronas | Más neuronas en la capa densa | 39 | 81,5 % |
| 6 · Sigmoide | Sigmoide en lugar de ReLU | 34 | 74,3 % |

El mejor es el modelo 4. En el conjunto de prueba, 1.931 imágenes que no se usan ni para entrenar ni para elegir, acierta el **82,5 %**. Al azar sería un 16,7 %.

<p align="center"><img src="figuras/comparativa.png" width="680" alt="Accuracy de validación de cada modelo"></p>

Lo más importante que hemos sacado:

1. Añadir una capa convolucional es lo que más mejora la red, del 79,0 % al 82,9 %. Más filtros o más neuronas ayudan, pero menos.
2. El learning rate importa mucho: con 0,0001 la red aprende demasiado despacio para 40 épocas.
3. ReLU funciona mejor que la sigmoide (79,0 % frente a 74,3 %), que aprende más despacio por el desvanecimiento del gradiente.
4. Las gráficas dicen cuándo parar: la red de partida empieza a sobreajustar después de la época 33.
5. Los fallos se concentran en las espirales, que a 64 × 64 píxeles se parecen mucho entre sí.

## Qué pide la práctica y dónde está

| Lo que pide el enunciado | Dónde está |
|---|---|
| Dataset de 4 a 7 clases, con al menos 20 imágenes de entrenamiento y 5 de validación por clase | 6 clases de Galaxy10 DECaLS, con 9.009 imágenes de entrenamiento, 1.931 de validación y 1.931 de prueba |
| Ver cómo evoluciona el accuracy de entrenamiento y de validación con el diccionario `history` | Gráficas de accuracy y pérdida de los seis modelos, con la mejor época marcada (sección 6) |
| Data augmentation en el conjunto de entrenamiento | Volteos y giros aleatorios con `RandomHorizontalFlip`, `RandomVerticalFlip` y `RandomRotation(180)` (sección 3) |
| Probar varias configuraciones de hiperparámetros y quedarse con la mejor | Seis modelos que cambian el learning rate, los filtros, las capas convolucionales, las neuronas y la función de activación (secciones 5 y 7) |
| Explicar cómo y por qué funciona la entropía cruzada | Sección 10: teoría, cálculo a mano frente a `nn.CrossEntropyLoss` y comparación con el error cuadrático |

Además, el mejor modelo se guarda con `torch.save(model.state_dict(), ...)` y se vuelve a cargar para comprobar que da el mismo resultado (sección 9).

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

Todas se reducen a 64 × 64 píxeles una sola vez, para que cada época tarde poco, y se normalizan entre −1 y 1. En entrenamiento, además, se voltean y se giran al azar en cada época: una galaxia no tiene arriba ni abajo, así que son imágenes nuevas igual de válidas.

## La red y el entrenamiento

- Capas convolucionales de 5 × 5, cada una con su función de activación y un max pooling de 2 × 2 que deja la imagen a la mitad. Cada capa tiene el doble de filtros que la anterior.
- Una capa densa y la de salida, con 6 números (logits). No lleva softmax porque `nn.CrossEntropyLoss` la aplica por dentro.
- Adam, `nn.CrossEntropyLoss`, lotes de 64 y 40 épocas, con la misma semilla en todos los modelos.
- En cada época se mide la validación. Los pesos de la mejor época se guardan con `copy.deepcopy(model.state_dict())` y son los que se usan al final.

## Cuándo parar de entrenar

En cada modelo miramos la pérdida y el accuracy de entrenamiento y de validación:

- La pérdida tiene que ir bajando; cuando se aplana, la red ya no aprende más.
- La validación suele quedarse un poco por debajo del entrenamiento.
- Si el entrenamiento sigue mejorando pero la validación empeora, hay sobreajuste y la red pierde capacidad de generalización. Hay que cortar en la cima de la validación, que es la línea gris.

<p align="center"><img src="figuras/curvas_modelo1.png" width="820" alt="Accuracy y pérdida de la red de partida"></p>

En la red de partida, la validación llega a su cima en la época 33 (79,0 %) y después baja hasta el 76,8 %, mientras el entrenamiento sigue subiendo. La pérdida de validación también sube al final, de 0,554 a 0,619. En las primeras épocas pasa lo contrario, la validación va por encima del entrenamiento: el accuracy de entrenamiento se mide con imágenes giradas y volteadas, que son más difíciles, y como media de la época mientras los pesos todavía cambian.

## El mejor modelo

<p align="center"><img src="figuras/matriz_confusion.png" width="520" alt="Matriz de confusión del mejor modelo con el conjunto de prueba"></p>

Acierta 1.593 de las 1.931 imágenes de prueba. Las elípticas redondas y las galaxias de canto son las más fáciles, con más del 92 % de aciertos. Donde más falla es entre las espirales: confunde 105 veces las cerradas con las abiertas, porque a 64 × 64 píxeles los brazos y la barra se ven poco.

Los pesos están en `modelos/mejor_modelo.pth`. Para cargarlos hace falta la clase `ConvNet` del cuaderno:

```python
model = ConvNet(filtros=16, capas=3, neuronas=120, activacion=nn.ReLU)
model.load_state_dict(torch.load('modelos/mejor_modelo.pth', map_location='cpu'))
model.eval()
```

## La entropía cruzada

La red da 6 números y la softmax los convierte en probabilidades que suman 1. La entropía cruzada de cada imagen es menos el logaritmo de la probabilidad que la red le da a la clase correcta:

$$\text{CE} = -\frac{1}{m}\sum_{i=1}^{m}\log \hat{y}_{i,c^*}$$

- Castiga mucho los errores seguros: $-\log p$ crece sin límite cuando $p \to 0$, mientras que el error cuadrático tiene un tope.
- Su gradiente respecto a los logits es $\hat{y} - y$, el error de la predicción, y no se desvanece. Con el error cuadrático pasa por la derivada de la softmax, que casi se anula cuando la red está muy segura aunque se equivoque.

En el cuaderno la calculamos a mano con una imagen de prueba de cada clase y da lo mismo que `nn.CrossEntropyLoss` (0,2711 de media). La red está muy segura en cuatro clases y duda en las dos espirales sin barra, que son las que más confunde.

<p align="center"><img src="figuras/entropia_cruzada.png" width="620" alt="Entropía cruzada y error cuadrático según la probabilidad de la clase correcta"></p>

## Cómo ejecutarlo

En Google Colab: se abre con el botón de arriba, se activa la GPU (Entorno de ejecución → Cambiar tipo de entorno de ejecución) y se ejecutan todas las celdas. La primera descarga los 2,7 GB de Galaxy10 en un par de minutos, y el cuaderno entero tarda alrededor de media hora en una GPU T4.

## Estructura

```
GalaxIA-practica/
├── GalaxIA.ipynb            el cuaderno de la práctica, ya ejecutado en Colab
├── modelos/
│   └── mejor_modelo.pth     pesos del mejor modelo (3 capas convolucionales)
├── figuras/                 las gráficas de este README, sacadas del cuaderno
└── requirements.txt
```

## Créditos

- Galaxy10 DECaLS: H. Leung y J. Bovy, [astroNN](https://github.com/henrysky/astroNN). Imágenes del [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) y etiquetas de [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414) (Walmsley et al. 2022).
- Práctica hecha en grupo.
