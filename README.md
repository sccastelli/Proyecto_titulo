
# Clasificación de Grade Group Prostático mediante Modelos Fundacionales de Histopatología y Variables Clínicas

**Proyecto de Título — Ingeniería, Universidad de los Andes**

**Autora:** Sofía Castelli  
**Profesor guía:** Miguel Carrasco  
**Estado:** Etapa experimental finalizada; memoria en redacción  
**Última actualización:** 8 de diciembre de 2026

---

## 1. Descripción del proyecto

Este repositorio contiene las implementaciones desarrolladas durante una investigación académica sobre modelos fundacionales de histopatología y estrategias de integración multimodal aplicadas a la clasificación de Grade Group (GG) prostático.

La investigación tiene un enfoque principalmente teórico, metodológico y explicativo. Busca comprender el funcionamiento de los modelos fundacionales, estudiar sus representaciones visuales y analizar su comportamiento al incorporar información clínica.

Los experimentos constituyen una aplicación exploratoria sobre una cohorte limitada de pacientes, destinada a complementar el estudio conceptual de los modelos.

Se consideran dos modalidades de información:

- Información visual: representaciones obtenidas de imágenes histopatológicas digitalizadas.
- Información clínica: variables tabulares asociadas a los pacientes.

La investigación estudia los modelos fundacionales TITAN y PRISM2, sus mecanismos de representación visual y su utilización mediante clasificadores posteriores de aprendizaje automático.

**Este proyecto no constituye un sistema de diagnóstico médico ni ha sido validado para uso clínico.**

---

## 2. Objetivos de la investigación

### 2.1. Objetivo general

Estudiar modelos fundacionales de histopatología y estrategias de integración multimodal para comprender su funcionamiento y analizar su aplicación exploratoria a la clasificación de Grade Group prostático.

### 2.2. Objetivos específicos

1. Estudiar los fundamentos de la patología digital y los modelos fundacionales aplicados a imágenes histopatológicas.
2. Caracterizar y preparar un conjunto de datos de biopsias prostáticas digitalizadas y variables clínicas.
3. Implementar procedimientos de extracción de representaciones visuales mediante TITAN y PRISM2.
4. Estudiar estrategias de reducción dimensional e integración multimodal.
5. Comparar clasificadores visuales y multimodales mediante un protocolo experimental controlado.
6. Analizar la estabilidad, incertidumbre y limitaciones de los resultados.
7. Examinar la contribución de las modalidades visual y clínica mediante técnicas de explicabilidad.
8. Establecer una base metodológica reproducible para investigaciones posteriores.

---

## 3. Fundamentos y modelos utilizados

### 3.1. Patología digital

La patología digital permite representar preparaciones histológicas mediante imágenes digitalizadas de alta resolución, conocidas como Whole-Slide Images (WSI).

Debido a sus dimensiones, estas imágenes requieren procedimientos específicos de procesamiento, entre ellos:

- Identificación de regiones con tejido.
- Extracción de parches.
- Obtención de representaciones regionales.
- Agregación de información visual.
- Construcción de representaciones globales.

Este proyecto utiliza modelos fundacionales previamente entrenados para obtener representaciones numéricas de las imágenes histopatológicas.

### 3.2. CONCH

CONCH es un modelo fundacional visual-lingüístico desarrollado para aplicaciones de patología computacional.

Dentro del flujo de trabajo de TITAN, participa en la extracción de características de regiones histopatológicas.

Su utilización permite transformar parches de imágenes microscópicas en representaciones numéricas que posteriormente pueden ser procesadas por modelos de representación global.

### 3.3. TITAN

TITAN es un modelo fundacional diseñado para generar representaciones de imágenes histopatológicas completas.

En esta investigación se utiliza como extractor de características visuales, aprovechando representaciones aprendidas durante su entrenamiento previo.

El conjunto de datos consolidado contiene embeddings TITAN de 768 dimensiones por paciente.

Los pesos originales del modelo no se entrenan nuevamente como parte de la comparación experimental final.

### 3.4. PRISM2

PRISM2 es un modelo fundacional de patología computacional que integra mecanismos de representación visual y procesamiento multimodal.

Su incorporación permite estudiar una segunda estrategia de representación histopatológica y comparar su comportamiento con TITAN bajo condiciones experimentales comunes.

En el conjunto de datos consolidado, las representaciones PRISM2 contienen 2.560 dimensiones por paciente.

La implementación se encuentra en el directorio `prism2/scripts/`.

### 3.5. Comparación de representaciones

| Característica | TITAN | PRISM2 |
|---|---:|---:|
| Dimensiones originales por paciente | 768 | 2.560 |
| Componentes PCA | 32 | 32 |
| Pacientes evaluados | 79 | 79 |
| Variables clínicas | 2 | 2 |
| Clasificadores finales | LR y SVM | LR y SVM |
| Escenarios de clasificación | 4 y 5 clases | 4 y 5 clases |

La reducción a una dimensionalidad común facilita la comparación experimental entre ambas representaciones.

No implica que los componentes principales de ambos modelos sean equivalentes ni que representen las mismas características histopatológicas.


### 3.6. Recursos oficiales y publicaciones científicas

Los modelos fundacionales utilizados fueron desarrollados por terceros.

#### CONCH — Mahmood Lab

- [Repositorio oficial](https://github.com/mahmoodlab/CONCH)
- [Modelo en Hugging Face](https://huggingface.co/MahmoodLab/CONCH)
- [Artículo científico — Nature Medicine, 2024](https://doi.org/10.1038/s41591-024-02856-4)

#### TITAN — Mahmood Lab

- [Repositorio oficial](https://github.com/mahmoodlab/TITAN)
- [Modelo en Hugging Face](https://huggingface.co/MahmoodLab/TITAN)
- [Artículo científico — Nature Medicine, 2025](https://doi.org/10.1038/s41591-025-03982-3)

TITAN utiliza CONCH v1.5 como extractor de características regionales.

#### PRISM2 — Paige AI y Microsoft Research

- [Modelo oficial en Hugging Face](https://huggingface.co/paige-ai/Prism2)
- [Documentación y ejemplos de implementación](https://huggingface.co/paige-ai/Prism2/blob/main/README.md)
- [Artículo científico — Nature Medicine, 2026](https://doi.org/10.1038/s41591-026-04521-4)
- [Código oficial de evaluación mediante linear probing](https://doi.org/10.5281/zenodo.19056118)

#### Virchow2 — Paige AI

- [Modelo oficial en Hugging Face](https://huggingface.co/paige-ai/Virchow2)

Virchow2 se utiliza como extractor de características regionales dentro del flujo de procesamiento de PRISM2.

#### SHAP

- [Repositorio oficial](https://github.com/shap/shap)
- [Documentación oficial](https://shap.readthedocs.io/)
- [Artículo original — A Unified Approach to Interpreting Model Predictions, 2017](https://arxiv.org/abs/1705.07874)

#### Condiciones de acceso y uso

Los pesos originales de los modelos fundacionales no se distribuyen en este repositorio.

Su descarga puede requerir autenticación, autorización previa y aceptación de las condiciones de uso en Hugging Face.

La utilización de estos modelos debe respetar sus respectivas licencias y restricciones de investigación académica.

El código completo de entrenamiento original de PRISM2 no está disponible públicamente. Sin embargo, sus pesos, documentación y ejemplos de inferencia están disponibles a través de sus recursos oficiales.

## 4. Conjunto de datos

### 4.1. Cohorte experimental

La evaluación consolidada utiliza 79 pacientes con representaciones histopatológicas y variables clínicas disponibles para ambos modelos fundacionales.

Las imágenes originales corresponden a biopsias prostáticas digitalizadas en formato `.svs`.

La unidad de análisis de la evaluación final corresponde al paciente o caso consolidado.

### 4.2. Variable objetivo

La variable objetivo corresponde al Grade Group prostático.

Se estudian dos escenarios experimentales:

- Clasificación de cinco Grade Groups originales.
- Clasificación de cuatro clases mediante la agrupación de GG4 y GG5.

| Grade Group | Cinco clases | Cuatro clases |
|---|---:|---:|
| GG1 | 11 | 11 |
| GG2 | 36 | 36 |
| GG3 | 14 | 14 |
| GG4 | 12 | — |
| GG5 | 6 | — |
| GG4 + GG5 | — | 18 |
| Total | 79 | 79 |

La agrupación de GG4 y GG5 constituye una decisión experimental destinada a estudiar el efecto de modificar la definición de la variable objetivo frente al desbalance de clases.

No implica que ambos grupos sean clínicamente equivalentes.

### 4.3. Variables clínicas

La configuración multimodal final utiliza:

| Variable | Tipo |
|---|---|
| `age_at_diagnosis_pnb` | Numérica |
| `clinical_diagnosis_group` | Categórica |

El número de cores de biopsia fue excluido de la comparación experimental principal.

Durante el desarrollo se exploraron conjuntos de variables más amplios. Estas configuraciones corresponden a experimentos históricos y deben distinguirse de la evaluación consolidada.

La procedencia temporal de las variables clínicas debe verificarse antes de plantear cualquier aplicación predictiva.

### 4.4. Confidencialidad

No se distribuyen en este repositorio:

- Imágenes histopatológicas originales.
- Datos clínicos individuales.
- Identificadores de pacientes.
- Embeddings individuales.
- Predicciones individuales.
- Archivos SHAP asociados a pacientes.
- Pesos de modelos entrenados con datos restringidos.

La reproducción completa requiere acceso institucional autorizado a los datos originales.

---

## 5. Arquitectura metodológica

### 5.1. Flujo general

```mermaid
flowchart TD
    A[Imagen histopatológica WSI] --> B[Preprocesamiento visual]
    B --> C[TITAN]
    B --> D[PRISM2]
    C --> E[Embedding 768 dimensiones]
    D --> F[Embedding 2560 dimensiones]
    E --> G[PCA 32 componentes]
    F --> H[PCA 32 componentes]
    I[Variables clínicas] --> J[Preprocesamiento clínico]
    G --> K[Configuración visual o multimodal]
    H --> K
    J --> K
    K --> L[Regresión logística o SVM]
    L --> M[Predicción Grade Group]
    M --> N[Evaluación OOF]
    N --> O[Análisis estadístico]
    N --> P[Explicabilidad SHAP]
```

### 5.2. Preparación histopatológica

El flujo experimental contempla:

1. Revisión de las imágenes WSI disponibles.
2. Verificación de magnificación y resolución.
3. Detección de regiones con tejido.
4. Extracción de parches histopatológicos.
5. Obtención de representaciones visuales.
6. Consolidación de embeddings por caso.
7. Vinculación con las variables clínicas autorizadas.

Los procedimientos específicos de extracción dependen de la arquitectura de cada modelo fundacional.

### 5.3. Reducción dimensional mediante PCA

Los embeddings originales poseen una dimensionalidad elevada en relación con el tamaño de la cohorte.

Por este motivo, la evaluación final utiliza análisis de componentes principales (PCA) para reducir ambas representaciones visuales a 32 componentes.

El procedimiento contempla:

1. Estandarización de las características visuales.
2. Ajuste de PCA utilizando los datos de entrenamiento.
3. Transformación de los datos de entrenamiento y evaluación.

PCA se ajusta de forma independiente dentro de las particiones correspondientes de validación cruzada.

No se ajusta utilizando conjuntamente pacientes de entrenamiento y evaluación.

### 5.4. Preprocesamiento clínico

La variable numérica se procesa mediante:

- Imputación por mediana.
- Estandarización.

La variable categórica se procesa mediante:

- Imputación por la categoría más frecuente.
- Codificación One-Hot.
- Manejo de categorías desconocidas durante la evaluación.

Estos procedimientos se integran en el pipeline de clasificación.

### 5.5. Configuración visual

El clasificador recibe exclusivamente los 32 componentes principales obtenidos a partir de las representaciones histopatológicas.

```text
Embedding visual
       |
Estandarización
       |
      PCA
       |
32 componentes
       |
Clasificador
       |
Grade Group
```

### 5.6. Configuración multimodal

El clasificador recibe una representación conjunta formada por los componentes visuales y las variables clínicas transformadas.

```text
Embedding visual       Variables clínicas
       |                       |
Estandarización        Preprocesamiento
       |                       |
      PCA                      |
       |                       |
32 componentes                 |
       |                       |
       +-----------+-----------+
                   |
             Concatenación
                   |
              Clasificador
                   |
              Grade Group
```

La integración corresponde a una estrategia de fusión a nivel de características.

La denominación multimodal se refiere a las entradas utilizadas por el clasificador posterior, independientemente de las modalidades empleadas durante el entrenamiento original del modelo fundacional.

---

## 6. Clasificadores

### 6.1. Regresión logística

La regresión logística se utiliza como clasificador multiclase sobre las representaciones visuales o multimodales.

Configuración experimental:

- Número máximo de iteraciones: 3.000.
- Ponderación balanceada de clases.
- Semilla aleatoria: 42.

Valores evaluados para el parámetro de regularización C:

```text
0.01, 0.1, 1.0, 10.0
```

### 6.2. Máquinas de vectores de soporte

Se utiliza SVM con kernel de base radial (RBF).

Configuración experimental:

- Kernel RBF.
- Ponderación balanceada de clases.
- Estimación de probabilidades habilitada.
- Semilla aleatoria: 42.

Hiperparámetros evaluados:

```text
C:     0.1, 1.0, 10.0
Gamma: scale, 0.01, 0.1
```

### 6.3. Experimentos históricos

Durante el desarrollo también se estudiaron:

- Clasificadores exclusivamente clínicos.
- Redes neuronales visuales.
- Redes neuronales multimodales.
- Estrategias de pooling.
- Mecanismos de atención.
- Fusión mediante mecanismos de compuertas.
- Funciones de pérdida ordinal.
- Ablación de variables clínicas.
- Diferentes configuraciones de PCA.

Estas implementaciones se conservan como antecedentes metodológicos.

No forman parte de la matriz principal de 16 configuraciones utilizada para la comparación final entre TITAN y PRISM2.

---

## 7. Diseño experimental final

### 7.1. Configuraciones

La evaluación principal considera cuatro dimensiones experimentales:

| Dimensión | Alternativas |
|---|---|
| Modelo fundacional | TITAN / PRISM2 |
| Modalidad | Visual / Visual + Clínica |
| Clasificador | LR / SVM |
| Variable objetivo | 5 clases / 4 clases |

Esto genera un total de:

```text
2 modelos x 2 modalidades x 2 clasificadores x 2 escenarios
= 16 configuraciones experimentales
```

Para cada escenario se evalúan las siguientes configuraciones:

| ID | Representación | Modalidad | Clasificador |
|---|---|---|---|
| E1 | TITAN | Visual | LR |
| E2 | TITAN | Multimodal | LR |
| E3 | TITAN | Visual | SVM |
| E4 | TITAN | Multimodal | SVM |
| E5 | PRISM2 | Visual | LR |
| E6 | PRISM2 | Multimodal | LR |
| E7 | PRISM2 | Visual | SVM |
| E8 | PRISM2 | Multimodal | SVM |

### 7.2. Validación cruzada anidada

Se utiliza un protocolo de validación cruzada anidada.

- Cinco folds externos estratificados.
- Tres folds internos estratificados.
- Semilla externa: 42.
- Semilla interna: 42 más el número de fold.
- Selección de hiperparámetros mediante balanced accuracy.

Los folds internos permiten seleccionar hiperparámetros utilizando exclusivamente los pacientes de entrenamiento del fold externo.

La evaluación final se realiza sobre pacientes no utilizados para ajustar el clasificador correspondiente.

Los procedimientos de escalamiento, imputación, codificación y PCA forman parte del pipeline y se ajustan dentro de las particiones de entrenamiento correspondientes.

### 7.3. Predicciones fuera de muestra

Las predicciones Out-of-Fold (OOF) permiten obtener una predicción por paciente para cada configuración experimental.

Cada predicción se obtiene mediante un clasificador que no fue entrenado con ese paciente.

La comparación principal utiliza las predicciones OOF consolidadas.

### 7.4. Métricas

Se consideran las siguientes métricas:

- Accuracy.
- Balanced accuracy.
- Precision macro.
- Recall macro.
- F1-macro.
- AUC multiclase One-vs-Rest.
- Matrices de confusión.

Balanced accuracy y F1-macro resultan especialmente relevantes debido al desbalance de la cohorte.

### 7.5. Análisis complementarios

La evaluación incluye:

- Comparación visual frente a multimodal.
- Comparación TITAN frente a PRISM2.
- Estabilidad del desempeño entre folds.
- Análisis de cambios individuales de clasificación.
- Bootstrap pareado sobre predicciones OOF.
- Análisis comparativo de explicabilidad mediante SHAP.

---

## 8. Resultados experimentales principales

Los resultados corresponden a una evaluación interna y exploratoria.

Las métricas se presentan en porcentajes.

### 8.1. Clasificación de cinco clases

| Modelo | Accuracy | Balanced accuracy | F1-macro | AUC |
|---|---:|---:|---:|---:|
| TITAN + LR | 36.71 | 34.96 | 34.57 | 64.89 |
| TITAN + Clínica + LR | 39.24 | 37.18 | 36.74 | 65.38 |
| TITAN + SVM | 39.24 | 29.26 | 30.11 | 49.30 |
| TITAN + Clínica + SVM | 39.24 | 29.26 | 30.11 | 49.19 |
| PRISM2 + LR | 35.44 | 30.21 | 30.85 | 59.93 |
| PRISM2 + Clínica + LR | 35.44 | 30.21 | 30.85 | 59.75 |
| PRISM2 + SVM | 35.44 | 29.34 | 28.89 | 52.52 |
| PRISM2 + Clínica + SVM | 36.71 | 29.89 | 29.51 | 52.53 |

La configuración TITAN + Clínica + LR obtiene la mayor balanced accuracy del escenario de cinco clases, con un valor de 37.18%.

### 8.2. Clasificación de cuatro clases

| Modelo | Accuracy | Balanced accuracy | F1-macro | AUC |
|---|---:|---:|---:|---:|
| TITAN + LR | 40.51 | 36.88 | 36.61 | 67.46 |
| TITAN + Clínica + LR | 40.51 | 36.88 | 36.65 | 67.40 |
| TITAN + SVM | 35.44 | 38.14 | 35.35 | 57.35 |
| TITAN + Clínica + SVM | 35.44 | 38.14 | 35.35 | 57.40 |
| PRISM2 + LR | 36.71 | 33.91 | 33.45 | 58.87 |
| PRISM2 + Clínica + LR | 36.71 | 33.91 | 33.41 | 59.14 |
| PRISM2 + SVM | 48.10 | 46.98 | 45.27 | 56.35 |
| PRISM2 + Clínica + SVM | 48.10 | 46.98 | 45.27 | 56.27 |

PRISM2 con SVM obtiene la mayor balanced accuracy del escenario de cuatro clases, alcanzando 46.98%, tanto en su configuración visual como multimodal.

TITAN con regresión logística visual obtiene la mayor AUC de este escenario, con 67.46%.

### 8.3. Interpretación comparativa

Los resultados muestran que el comportamiento de las representaciones depende de la interacción entre:

- El modelo fundacional.
- El clasificador posterior.
- La definición de la variable objetivo.
- La información clínica incorporada.

No se identifica un modelo fundacional universalmente superior en todas las configuraciones.

Los escenarios de cuatro y cinco clases representan problemas de clasificación diferentes y no deben compararse directamente como si fueran una misma tarea.

### 8.4. Incertidumbre mediante bootstrap

Se realizaron comparaciones pareadas utilizando 10.000 remuestreos bootstrap sobre las predicciones OOF.

| Comparación visual | Diferencia de BA PRISM2 - TITAN | IC 95% |
|---|---:|---:|
| LR, cinco clases | -4.75 pp | [-22.04, 12.84] |
| SVM, cuatro clases | +8.84 pp | [-8.07, 25.67] |

Ambos intervalos incluyen cero.

Por lo tanto, los resultados no permiten establecer una superioridad concluyente de un modelo fundacional sobre el otro.

Esto tampoco constituye evidencia de equivalencia entre los modelos.

### 8.5. Aporte de la información clínica

La incorporación de las variables clínicas produjo cinco cambios de clasificación entre 632 comparaciones pareadas de predicciones visuales y multimodales.

Esto representa aproximadamente un 0.79% de las comparaciones.

Bajo las configuraciones estudiadas, no se observa una mejora consistente asociada a la incorporación de información clínica.

Este resultado no implica que las variables clínicas carezcan de relevancia médica.

Su interpretación debe limitarse a las variables, representaciones, clasificadores y cohorte utilizados en esta investigación.

---

## 9. Explicabilidad mediante SHAP

### 9.1. Objetivo

Se incorpora SHAP (SHapley Additive exPlanations) como herramienta complementaria para estudiar la contribución de las características visuales y clínicas a las puntuaciones de los clasificadores.

El análisis final compara:

- TITAN + Clínica + LR.
- PRISM2 + Clínica + LR.

Ambas configuraciones corresponden al escenario de cinco clases.

### 9.2. Procedimiento

Se utiliza SHAP LinearExplainer con un conjunto de referencia formado exclusivamente por los pacientes de entrenamiento del fold externo correspondiente.

Para cada fold:

1. Se recuperan los hiperparámetros seleccionados en la evaluación original.
2. Se reconstruye el pipeline experimental.
3. Se ajusta utilizando los pacientes de entrenamiento.
4. Se verifican las predicciones frente a las predicciones OOF originales.
5. Se transforman las características de entrenamiento y evaluación.
6. Se calculan las explicaciones SHAP sobre los pacientes de evaluación.
7. Se verifica la propiedad aditiva de las explicaciones.

Las explicaciones se calculan sobre las puntuaciones lineales del clasificador anteriores a la transformación softmax.

### 9.3. Auditoría de reproducibilidad

| Indicador | Resultado |
|---|---:|
| Pacientes únicos | 79 |
| Modelos evaluados | 2 |
| Folds externos verificados | 10 |
| Predicciones explicadas | 158 |
| Características transformadas por paciente | 37 |
| Registros SHAP individuales | 29.230 |
| Coincidencia de clasificaciones originales | 100% |
| Diferencia máxima de probabilidades | 1.11e-16 |

La reconstrucción de los clasificadores reprodujo las predicciones originales dentro de la precisión numérica.

### 9.4. Contribución por modalidad

Las proporciones agregadas de contribución SHAP absoluta para la clase predicha fueron:

| Modelo | Visual | Clínica |
|---|---:|---:|
| TITAN + Clínica + LR | 99.525% | 0.475% |
| PRISM2 + Clínica + LR | 99.637% | 0.363% |

Ambas configuraciones presentan un predominio de las características visuales.

### 9.5. Importancia de variables clínicas

Considerando las explicaciones correspondientes a las cinco clases:

| Variable | TITAN | PRISM2 |
|---|---:|---:|
| Edad al diagnóstico | 0.020573 | 0.030379 |
| Diagnóstico clínico | 0.009812 | 0.013615 |

La edad al diagnóstico presenta una mayor importancia SHAP absoluta que el grupo de diagnóstico clínico en ambos clasificadores.

Los valores absolutos entre modelos deben interpretarse con precaución debido a las diferencias en las escalas de sus puntuaciones y en los hiperparámetros seleccionados.

### 9.6. Alcance y limitaciones

SHAP permite analizar el comportamiento de los clasificadores posteriores, pero no explica directamente los mecanismos internos de TITAN o PRISM2.

Las características visuales corresponden a componentes principales, no a regiones histológicas directamente identificables.

Los componentes PCA se ajustan de manera independiente en cada fold, por lo que no deben interpretarse como características equivalentes entre particiones.

Las contribuciones agregadas también dependen del número de características pertenecientes a cada modalidad.

Las explicaciones SHAP no constituyen evidencia causal ni validación clínica.

### 9.7. Implementación

El código de la evaluación comparativa se encuentra en:

```text
prism2/scripts/explicabilidad_shap_comparativa.py
```

Los resultados individuales se mantienen fuera del repositorio por razones de confidencialidad.

---

## 10. Estructura del repositorio

```text
Proyecto_titulo/
|
|-- README.md
|-- .gitignore
|
|-- scripts/
|   |-- auditar_wsi.py
|   |-- revisar_magnificacion.py
|   |-- detectar_tejido.py
|   |-- auditar_tejido.py
|   |-- extraer_conch_prueba.py
|   |-- procesar_titan_masivo.py
|   |-- agregar_embeddings_por_caso.py
|   |-- crear_dataset_tabular.py
|   |-- crear_target_grade_group.py
|   |-- crear_dataset_fusion_multimodal.py
|   |-- comparar_modelos_simples_nested.py
|   |-- comparar_modelos_simples_nested_4gg.py
|   |-- comparar_modelos_clinicos.py
|   |-- ablacion_clinica_4gg.py
|   |-- permutacion_clinica_4gg.py
|   |-- explicabilidad_shap_multimodal.py
|   |-- explicabilidad_shap_oof.py
|   `-- ...
|
|-- prism2/
|   `-- scripts/
|       |-- probar_virchow2_wsi.py
|       |-- piloto_prism2_completo.py
|       |-- procesar_prism2_masivo.py
|       |-- agregar_embeddings_por_caso.py
|       |-- comparar_titan_prism2.py
|       `-- explicabilidad_shap_comparativa.py
|
|-- modelo_multimodal/
|   `-- src/
|       |-- dataset.py
|       |-- modelo.py
|       |-- entrenar_visual_cv.py
|       |-- entrenar_multimodal_cv.py
|       `-- ...
|
`-- resultados/
    `-- cierre_experimental/
        `-- 06_graficos/
```

### 10.1. Código principal

La comparación experimental definitiva se encuentra en:

```text
prism2/scripts/comparar_titan_prism2.py
```

La explicabilidad comparativa definitiva se encuentra en:

```text
prism2/scripts/explicabilidad_shap_comparativa.py
```

### 10.2. Código histórico

Los directorios `scripts/` y `modelo_multimodal/src/` contienen implementaciones desarrolladas durante distintas etapas de la investigación.

No todos los scripts corresponden a la configuración experimental definitiva.

Su conservación permite estudiar la evolución metodológica y recuperar decisiones adoptadas durante el desarrollo.

### 10.3. Archivos locales excluidos

Los siguientes recursos pueden existir en el entorno institucional, pero no se distribuyen mediante GitHub:

- `preparacion/`: datos y archivos de preparación.
- `titan/`: implementación externa y pesos.
- `prism2/embeddings/`: representaciones visuales.
- `prism2/resultados/`: resultados experimentales.
- `prism2/logs/`: registros de ejecución.
- `resultados_finales_cierre/`: resultados consolidados.
- `dashboard_memoria/`: visualizaciones locales.
- Entornos virtuales y respaldos comprimidos.

---

## 11. Reproducción de los experimentos

### 11.1. Requisitos generales

La reproducción completa requiere:

- Acceso institucional autorizado a las WSI.
- Datos clínicos y etiquetas Grade Group.
- Identificadores de caso para vincular modalidades.
- Acceso autorizado a los modelos fundacionales.
- Entorno Python compatible.
- Dependencias específicas de extracción histopatológica.
- Recursos computacionales adecuados.

El repositorio permite revisar el código y la metodología, pero no contiene todos los recursos necesarios para ejecutar el flujo completo de manera independiente.

### 11.2. Dependencias verificadas

El entorno utilizado para el cierre de explicabilidad comparativa contiene:

| Dependencia | Versión |
|---|---|
| Python | 3.10 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Scikit-learn | 1.7.2 |
| SciPy | 1.15.3 |
| Matplotlib | 3.10.9 |
| SHAP | 0.49.1 |

Estas versiones corresponden al entorno verificado durante el análisis final de SHAP.

La extracción de embeddings puede requerir dependencias adicionales y entornos específicos de cada modelo.

### 11.3. Orden metodológico

| Etapa | Implementación principal |
|---|---|
| Auditoría de imágenes | `scripts/auditar_wsi.py` |
| Detección de tejido | `scripts/detectar_tejido.py` |
| Extracción TITAN | `scripts/procesar_titan_masivo.py` |
| Extracción PRISM2 | `prism2/scripts/procesar_prism2_masivo.py` |
| Agregación TITAN | `scripts/agregar_embeddings_por_caso.py` |
| Agregación PRISM2 | `prism2/scripts/agregar_embeddings_por_caso.py` |
| Preparación multimodal | `scripts/crear_dataset_fusion_multimodal.py` |
| Comparación final | `prism2/scripts/comparar_titan_prism2.py` |
| Explicabilidad final | `prism2/scripts/explicabilidad_shap_comparativa.py` |

Antes de ejecutar los scripts se deben revisar las rutas, entradas, configuraciones y requisitos de cada implementación.

### 11.4. Comparación experimental

Desde el directorio raíz del proyecto, utilizando el entorno institucional configurado:

```bash
prism2/.venv/bin/python prism2/scripts/comparar_titan_prism2.py
```

Este procedimiento requiere disponer previamente de los embeddings consolidados y de los datos clínicos autorizados.

### 11.5. Explicabilidad comparativa

Una vez disponibles los resultados originales de la comparación:

```bash
prism2/.venv/bin/python prism2/scripts/explicabilidad_shap_comparativa.py
```

El script verifica las predicciones originales antes de consolidar las explicaciones.

Si la auditoría no cumple los criterios establecidos, la ejecución se detiene.

Para reproducir los resultados se recomienda conservar la configuración original del entorno numérico y de los hilos de procesamiento.

### 11.6. Consideraciones de reproducibilidad

Se deben mantener:

- La misma cohorte de pacientes.
- Las definiciones originales de cuatro y cinco clases.
- Las variables clínicas seleccionadas.
- Las mismas particiones externas e internas.
- Los procedimientos de preprocesamiento.
- La configuración de PCA.
- Los hiperparámetros evaluados.
- Las métricas de clasificación.
- Las versiones de las dependencias.

La configuración de bibliotecas numéricas y procesamiento paralelo puede introducir diferencias en la reconstrucción de los clasificadores.

### 11.7. Experimentos históricos

Se conservan scripts de ablación y permutación clínica.

El script histórico `scripts/permutacion_clinica_4gg.py` presenta una inconsistencia conocida en el registro final por fold.

Este resumen debe revisarse antes de reutilizarlo.

Los experimentos históricos deben distinguirse de la comparación consolidada entre TITAN y PRISM2.

---

## 12. Limitaciones de la investigación

### Tamaño de la cohorte

La evaluación utiliza 79 pacientes, lo que limita la precisión de las estimaciones y la capacidad de generalización.

### Desbalance de clases

La distribución de Grade Groups es heterogénea, especialmente en las categorías de menor representación.

### Información clínica limitada

La configuración principal incorpora únicamente dos variables clínicas.

Los resultados no permiten generalizar sobre el valor de otras variables clínicas o estrategias de integración.

### Reducción dimensional

PCA conserva direcciones de variabilidad, pero no garantiza preservar todas las características discriminativas relevantes para la clasificación.

### Estrategia de integración

La concatenación constituye una estrategia específica de fusión y no representa todas las posibilidades de aprendizaje multimodal.

### Validación interna

La evaluación corresponde a la cohorte disponible.

No existe validación clínica externa dentro del alcance de esta investigación.

### Explicabilidad

SHAP se aplica a los clasificadores de regresión logística y no proporciona una localización espacial de las regiones histopatológicas responsables de las predicciones.

### Dependencia de datos restringidos

La reproducción completa requiere acceso institucional autorizado a los datos originales.

---

## 13. Continuación de la investigación

El proyecto proporciona una base metodológica para futuras investigaciones sobre modelos fundacionales y aprendizaje multimodal en histopatología.

Entre las posibles líneas de continuación se encuentran:

1. Evaluar los modelos sobre cohortes más grandes y diversas.
2. Incorporar variables clínicas adicionales con disponibilidad temporal verificada.
3. Estudiar estrategias alternativas de integración multimodal.
4. Evaluar mecanismos de clasificación ordinal.
5. Investigar métodos de calibración e incertidumbre.
6. Desarrollar explicaciones espaciales vinculadas a regiones histopatológicas.
7. Comparar nuevas representaciones fundacionales.
8. Realizar validación externa bajo las autorizaciones correspondientes.

Estas líneas corresponden a posibles extensiones y no constituyen experimentos pendientes de la evaluación final de esta memoria.

---

## 14. Orientación para futuros memoristas

Se recomienda comenzar en el siguiente orden:

1. Leer este README y comprender el alcance de la investigación.
2. Estudiar los fundamentos de patología digital y modelos fundacionales.
3. Revisar el flujo de preparación de imágenes.
4. Examinar las implementaciones de TITAN y PRISM2.
5. Revisar `prism2/scripts/comparar_titan_prism2.py`.
6. Comprender la validación cruzada anidada y el ajuste de los transformadores.
7. Revisar `prism2/scripts/explicabilidad_shap_comparativa.py`.
8. Consultar los experimentos históricos cuando resulte pertinente.
9. Obtener las autorizaciones institucionales necesarias.
10. Crear nuevas configuraciones en directorios independientes, sin sobrescribir los resultados originales.

El propósito del repositorio es conservar tanto las implementaciones como las decisiones metodológicas y limitaciones identificadas durante la investigación.

---

## 15. Consideraciones éticas y licencias

Este repositorio se destina exclusivamente a investigación académica.

Los datos de pacientes deben permanecer en sistemas institucionales autorizados.

El código propio desarrollado durante esta investigación no implica derechos de redistribución sobre los modelos fundacionales utilizados.

Las implementaciones externas y sus pesos están sujetos a sus respectivas licencias y condiciones de acceso.

Los resultados experimentales no deben interpretarse como diagnósticos médicos ni utilizarse para orientar decisiones clínicas.

---

## 16. Estado final del proyecto

| Etapa | Estado |
|---|---|
| Estudio de modelos fundacionales | Desarrollado |
| Preparación histopatológica | Finalizada |
| Extracción TITAN | Finalizada |
| Extracción PRISM2 | Finalizada |
| Integración multimodal | Finalizada |
| Comparación experimental | Finalizada |
| Evaluación de cuatro y cinco clases | Finalizada |
| Análisis de estabilidad | Finalizado |
| Bootstrap | Finalizado |
| Explicabilidad SHAP comparativa | Finalizada |
| Auditoría de reproducibilidad SHAP | Finalizada |
| Redacción de la memoria | En desarrollo |

La etapa experimental se cerró el 8 de diciembre de 2026.

El trabajo restante corresponde principalmente a la documentación, interpretación y redacción académica de la investigación.

---

**Autora:** Sofía Castelli

**Profesor guía:** Miguel Carrasco

**Institución:** Universidad de los Andes

**Proyecto de Título — Ingeniería**

**Última actualización:** 8 de diciembre de 2026
