# GalaxIA

Clasificador de galaxias con redes neuronales en PyTorch. Es nuestra práctica de redes neuronales: entrenamos varias redes, desde una red densa hasta transfer learning con VGG16, para clasificar fotos reales de galaxias tomadas por telescopio.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enrickq/GalaxIA-practica/blob/main/GalaxIA.ipynb)

<p align="center"><img src="resultados/figuras/mosaico_galaxias.jpg" width="620" alt="Seis galaxias de cada una de las siete clases"></p>

## Resultados

| | Modelo | Validación | Test |
|---|---|---:|---:|
| Mejor modelo | VGG16 + fine-tuning | 72,4 % | 70,5 % |
| Mejor red hecha por nosotros (en test) | CNN de 3 capas + data augmentation | 62,9 % | 60,0 % |
| Azar | | 14,3 % | 14,3 % |

<p align="center"><img src="resultados/figuras/comparativa_modelos.png" width="720" alt="Accuracy de validación y test de cada modelo"></p>

Lo más importante que hemos sacado:

1. Las convoluciones mejoran mucho a una red densa (del 35 % al 50 %), pero con pocas imágenes sobreajustan.
2. El data augmentation es lo que más mejora nuestras redes (+14 puntos). Una galaxia no tiene arriba ni abajo, así que girarla da imágenes nuevas igual de válidas.
3. Con sigmoides la red no aprende (14 %) por el desvanecimiento del gradiente. Con ReLU sí.
4. BatchNorm y Global Average Pooling quitan el sobreajuste y llevan nuestra red al 69,5 % en validación.
5. El transfer learning con VGG16 y fine-tuning da el mejor resultado: 70,5 % en test.
6. La entropía cruzada castiga mucho los errores seguros y su gradiente no se desvanece. En nuestra ejecución aprendió mejor que el error cuadrático (56 % frente a 41 % en test), pero al repetirla en Colab salió al revés, así que con una sola ejecución ese experimento no es concluyente.
7. Con una sola ejecución no se pueden comparar diferencias pequeñas: al repetir el cuaderno completo en Colab, los resultados cambian unos 5 puntos de media (la comparación está más abajo).

## Qué pide la práctica y dónde está

| Lo que pide el enunciado | Dónde está |
|---|---|
| Dataset de 4 a 7 clases, con al menos 20 imágenes de entrenamiento y 5 de validación por clase | 7 clases, cada una con 70 imágenes de entrenamiento, 15 de validación y 15 de test |
| Ver cómo evoluciona el accuracy de entrenamiento y de validación con el diccionario `history` | Gráficas de pérdida y accuracy de cada modelo, con la mejor época marcada |
| Data augmentation en el conjunto de entrenamiento | Giros y volteos aleatorios (`RandomRotation`, `RandomHorizontalFlip` y `RandomVerticalFlip`) |
| Probar varias configuraciones de hiperparámetros y quedarse con la mejor | 8 modelos, 5 configuraciones de hiperparámetros y una comparativa final |
| Explicar cómo y por qué funciona la entropía cruzada | Sección 7 del cuaderno: teoría, cálculo a mano y experimento frente al error cuadrático |

El código sigue la estructura de los apuntes: `ImageFolder` + `transforms.v2` + `DataLoader`, las funciones `run_epoch` y `fit` con el diccionario `history`, early stopping que recupera los mejores pesos con `copy.deepcopy(model.state_dict())` y guardado con `torch.save(model.state_dict(), ...)`.

## Datos

Usamos una parte de [Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html): fotos del DESI Legacy Imaging Surveys clasificadas por los voluntarios de [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo). Son 7 clases con 100 imágenes cada una (70 de entrenamiento, 15 de validación y 15 de test), elegidas al azar con [`src/preparar_dataset.py`](src/preparar_dataset.py).

| Clase | Cómo es |
|---|---|
| Elíptica redonda | Una bola de estrellas, rojiza y sin estructura |
| Elíptica en cigarro | Una elíptica muy alargada |
| Espiral barrada | Tiene una barra en el centro de la que salen los brazos |
| Espiral abierta | Brazos sueltos y sin barra |
| De canto sin bulbo | Un disco visto de lado, como una aguja |
| De canto con bulbo | Un disco de lado con un abultamiento en el centro |
| En fusión | Dos galaxias chocando |

Para el data augmentation, en cada época giramos las imágenes de entrenamiento un ángulo cualquiera y las volteamos al azar, porque una galaxia no tiene arriba ni abajo.

<p align="center"><img src="resultados/figuras/data_augmentation.jpg" width="760" alt="Una galaxia original y cinco versiones aumentadas"></p>

## Modelos

Todos usan Adam (menos los de SGD), `nn.CrossEntropyLoss` (menos el experimento con error cuadrático) y early stopping con paciencia 20 que recupera los mejores pesos. El mejor modelo se elige por validación; el test solo se mira al final.

| Modelo | Qué cambia | Épocas | Validación | Test |
|---|---|---:|---:|---:|
| 1 · Red densa | Una capa oculta de 256 neuronas | 55 | 35,2 % | 29,5 % |
| 2 · CNN 2 capas | La red de la clase 7 (Sign-Language) | 64 | 50,5 % | 41,0 % |
| 3 · CNN 3 capas | El "modelo tradicional" de la clase 9 | 40 | 48,6 % | 43,8 % |
| 4 · CNN 3 capas + augmentation | Giros y volteos aleatorios | 50 | 62,9 % | 60,0 % |
| 5 · CNN 3 capas con sigmoide | Sigmoide en lugar de ReLU | 21 | 14,3 % | 14,3 % |
| 6 · CNN BatchNorm + GAP | 4 capas, BatchNorm y Global Average Pooling | 87 | 69,5 % | 56,2 % |
| 6 · lr 0.0003 | Learning rate más bajo | 45 | 54,3 % | 52,4 % |
| 6 · lr 0.003 | Learning rate más alto | 72 | 53,3 % | 49,5 % |
| 6 · batch size 16 | Lotes más pequeños | 91 | 70,5 % | 57,1 % |
| 6 · batch size 64 | Lotes más grandes | 50 | 54,3 % | 47,6 % |
| 6 · SGD | SGD con momentum en lugar de Adam | 89 | 56,2 % | 56,2 % |
| 7 · VGG16 congelada | Transfer learning | 30 | 60,0 % | 57,1 % |
| 8 · VGG16 + fine-tuning | Último bloque descongelado, lr 0,00001 | 40 | 72,4 % | 70,5 % |
| 6 · SGD con MSE | Error cuadrático en lugar de entropía cruzada | 38 | 41,9 % | 41,0 % |

## Cuándo parar de entrenar: el sobreajuste

En cada modelo miramos la pérdida y el accuracy de entrenamiento y de validación:

- La pérdida tiene que ir bajando; cuando se aplana, la red ya no aprende más.
- La validación suele quedarse por debajo del entrenamiento.
- Si el entrenamiento sigue mejorando pero la validación empeora, hay sobreajuste y la red pierde capacidad de generalización. Hay que cortar en la cima de la validación, que es lo que hace el early stopping (la línea gris).

<p align="center"><img src="resultados/figuras/sobreajuste.png" width="820" alt="El modelo 3 sobreajusta y el modelo 6 no"></p>

- Modelo 3 (arriba): la pérdida de validación sube de 1,6 a 4,1 mientras la de entrenamiento baja. La red memoriza.
- Modelo 6 (abajo): con BatchNorm, GAP y data augmentation, las dos curvas van juntas.

## La entropía cruzada

La red da 7 números (logits) y la softmax los convierte en probabilidades. La entropía cruzada de cada imagen es menos el logaritmo de la probabilidad que la red le da a la clase correcta:

$$\text{CE} = -\frac{1}{m}\sum_{i=1}^{m}\log \hat{y}_{i,c^*}$$

- Castiga mucho los errores seguros: $-\log p$ crece sin límite cuando $p \to 0$, mientras que el error cuadrático está acotado.
- Su gradiente no se desvanece: respecto a los logits vale $\hat{y} - y$, el error de la predicción. Con el error cuadrático, el gradiente pasa por la derivada de la softmax y casi desaparece cuando la red está segura y se equivoca.

<p align="center"><img src="resultados/figuras/entropia_cruzada.png" width="560" alt="Pérdida de la entropía cruzada y del error cuadrático según la probabilidad de la clase correcta"></p>

En el cuaderno la calculamos a mano y da lo mismo que `nn.CrossEntropyLoss`. También entrenamos la misma red con las dos pérdidas. En nuestra ejecución, con error cuadrático la validación se quedó en torno al 40 %, pero al repetirlo en Colab salió al revés (51 % en test con error cuadrático y 42 % con entropía cruzada): con SGD las dos aprenden despacio y el early stopping cortó antes a la que se estancó. Con una sola ejecución de cada, el experimento no es concluyente; lo que sí está claro es la teoría.

<p align="center"><img src="resultados/figuras/ce_vs_mse.png" width="640" alt="Accuracy de validación con entropía cruzada y con error cuadrático"></p>

## El mejor modelo

<p align="center"><img src="resultados/figuras/matriz_confusion.png" width="520" alt="Matriz de confusión del mejor modelo en test"></p>

Los fallos tienen sentido: confunde espirales con y sin barra, galaxias de canto con y sin bulbo, y fusiones con elípticas o espirales.

<p align="center"><img src="resultados/figuras/predicciones.jpg" width="820" alt="Predicciones del mejor modelo: aciertos en verde y fallos en rojo"></p>

## Cómo ejecutarlo

En Google Colab: se abre con el botón de arriba, se activa la GPU (Entorno de ejecución → Cambiar tipo de entorno de ejecución) y se ejecutan todas las celdas. La primera descarga este repositorio con las imágenes.

En local:

```bash
git clone https://github.com/Enrickq/GalaxIA-practica.git
cd GalaxIA-practica
pip install -r requirements.txt
jupyter notebook GalaxIA.ipynb
```

Para clasificar una imagen con el modelo guardado:

```bash
python src/predecir.py data/galaxias/test/fusion/decals10_train_3644.jpg
```

## Colab frente a nuestra GPU

Los resultados de arriba son de ejecutar el cuaderno en un portátil con una NVIDIA RTX 4060 Laptop. Para comparar, ejecutamos el mismo cuaderno completo en Google Colab, con su GPU gratuita (Tesla T4). En los dos casos usamos PyTorch 2.14.1 y no hubo ningún error.

| | RTX 4060 Laptop | Colab (Tesla T4) |
|---|---:|---:|
| Cuaderno completo | 30,5 min | 24,1 min |
| Una época de nuestras CNN con data augmentation | ~2,4 s | ~1,4 s |
| Una época de VGG16 | ~5,3 s | ~5,1 s |

Colab terminó antes, pero no por la GPU: con VGG16, que es donde más trabaja la GPU, tardan lo mismo. La diferencia está en preparar las imágenes (leerlas, girarlas y recortarlas), que lo hace el procesador. En Colab se usan dos procesos a la vez (`num_workers = 2`) y en Windows solo uno; en el portátil, preparar las imágenes se lleva 1,6 de los 2,4 s de cada época. Además, el early stopping cortó cada entrenamiento en épocas distintas.

| Modelo | Validación RTX / Colab | Test RTX / Colab |
|---|---:|---:|
| 1 · Red densa | 35,2 % / 35,2 % | 29,5 % / 29,5 % |
| 2 · CNN 2 capas | 50,5 % / 50,5 % | 41,0 % / 45,7 % |
| 3 · CNN 3 capas | 48,6 % / 51,4 % | 43,8 % / 45,7 % |
| 4 · CNN 3 capas + augmentation | 62,9 % / 73,3 % | 60,0 % / 67,6 % |
| 5 · CNN 3 capas con sigmoide | 14,3 % / 14,3 % | 14,3 % / 14,3 % |
| 6 · CNN BatchNorm + GAP | 69,5 % / 66,7 % | 56,2 % / 63,8 % |
| 6 · lr 0.0003 | 54,3 % / 53,3 % | 52,4 % / 54,3 % |
| 6 · lr 0.003 | 53,3 % / 53,3 % | 49,5 % / 47,6 % |
| 6 · batch size 16 | 70,5 % / 75,2 % | 57,1 % / 65,7 % |
| 6 · batch size 64 | 54,3 % / 68,6 % | 47,6 % / 63,8 % |
| 6 · SGD | 56,2 % / 42,9 % | 56,2 % / 41,9 % |
| 7 · VGG16 congelada | 60,0 % / 57,1 % | 57,1 % / 57,1 % |
| 8 · VGG16 + fine-tuning | 72,4 % / 72,4 % | 70,5 % / 65,7 % |
| 6 · SGD con MSE | 41,9 % / 50,5 % | 41,0 % / 51,4 % |

Los números cambian de una ejecución a otra, unos 5 puntos de media, porque el entrenamiento tiene una parte aleatoria: el orden de las imágenes, los giros del data augmentation y pequeñas diferencias de cálculo entre una GPU y otra. Con 105 imágenes de validación, cada imagen es casi un 1 %.

- Sale igual en las dos: las convoluciones mejoran a la red densa, el data augmentation es la mayor mejora (+14 y +22 puntos en validación), la sigmoide no aprende, el learning rate 0,001 y el batch size 16 son los mejores, Adam supera a SGD y el fine-tuning mejora a VGG16 congelada (72,4 % en las dos).
- Cambia: el mejor modelo por validación (VGG16 con fine-tuning en la RTX y el modelo 6 con batch size 16 en Colab), cuál gana entre los modelos 4 y 6, y el experimento de entropía cruzada frente a error cuadrático. Para comparar diferencias pequeñas habría que repetir cada entrenamiento varias veces.

## Estructura

```
GalaxIA-practica/
├── GalaxIA.ipynb            el cuaderno de la práctica, ya ejecutado
├── data/
│   ├── galaxias/            train / val / test, una carpeta por clase
│   └── metadata.csv         de qué imagen de Galaxy10 sale cada una
├── modelos/
│   ├── mejor_modelo.pth     pesos del mejor modelo (VGG16 + fine-tuning)
│   └── mejor_modelo.json    qué arquitectura es y los nombres de las clases
├── resultados/
│   ├── comparativa.csv      resultados de todos los modelos
│   └── figuras/             las gráficas de este README
└── src/
    ├── preparar_dataset.py  descarga Galaxy10 y crea el subconjunto
    └── predecir.py          clasifica imágenes nuevas con el modelo guardado
```

## Créditos

- Galaxy10 DECaLS: H. Leung y J. Bovy, [astroNN](https://github.com/henrysky/astroNN). Imágenes del [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) y etiquetas de [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414) (Walmsley et al. 2022). Versión en Hugging Face: [`mwalmsley/galaxy10_decals`](https://huggingface.co/datasets/mwalmsley/galaxy10_decals).
- VGG16: K. Simonyan y A. Zisserman (2014), pesos de ImageNet de `torchvision.models`.
- Las imágenes se incluyen solo con fines educativos. El código tiene licencia [MIT](LICENSE).
