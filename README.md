
# Clasificación de Grade Group Prostático mediante Modelos Fundacionales de Histopatología y Variables Clínicas

**Proyecto de Título — Ingeniería, Universidad de los Andes**

**Autora:** Sofía Castelli
**Estado:** Investigación académica en desarrollo
**Última actualización:** Noviembre de 2026

---

## 1. Descripción del proyecto

Este repositorio contiene el código y la documentación de una investigación sobre la clasificación de grupos de grado histopatológico (*Grade Groups*, GG) en biopsias prostáticas mediante modelos de aprendizaje automático.

El trabajo estudia la posibilidad de combinar dos fuentes de información:

- **Información visual:** representaciones extraídas de imágenes histopatológicas digitalizadas mediante modelos fundacionales.
- **Información clínica:** variables tabulares asociadas a los pacientes.

El objetivo es evaluar si la integración de ambas modalidades mejora la clasificación respecto de utilizar exclusivamente información histopatológica.

La investigación tiene un enfoque principalmente metodológico y exploratorio. Los experimentos realizados constituyen una prueba de concepto sobre una cohorte limitada, no un sistema de diagnóstico clínico.

**Este proyecto no está diseñado ni validado para uso médico o diagnóstico.**

---

## 2. Objetivos

### Objetivo general

Estudiar y evaluar una metodología multimodal para la clasificación de Grade Group prostático, integrando representaciones visuales obtenidas mediante modelos fundacionales de histopatología con variables clínicas.

### Objetivos específicos

1. Caracterizar y preparar un conjunto de datos de biopsias prostáticas digitalizadas y sus variables clínicas.
2. Implementar un procedimiento de extracción de representaciones visuales mediante TITAN.
3. Construir modelos de clasificación visuales, clínicos y multimodales.
4. Evaluar su desempeño mediante validación cruzada.
5. Analizar el aporte de las variables clínicas y las limitaciones del enfoque.
6. Establecer una base reproducible para investigaciones posteriores.

---

## 3. Modelos y fundamentos

### 3.1. CONCH

CONCH es un modelo fundacional para histopatología que permite obtener representaciones de regiones de imágenes microscópicas.

En el flujo de trabajo utilizado, participa en la extracción de características de los parches histológicos que posteriormente se procesan mediante TITAN.

### 3.2. TITAN

TITAN es un modelo fundacional diseñado para generar representaciones de imágenes histopatológicas completas (*Whole-Slide Images*, WSI).

En este proyecto se utiliza para transformar la información visual de las biopsias en vectores numéricos que pueden emplearse en modelos de clasificación.

La representación visual obtenida tiene 768 dimensiones por caso en el conjunto de datos consolidado.

Para algunos experimentos, estas representaciones se reducen a 32 componentes mediante análisis de componentes principales (PCA).

**Importante:** TITAN es un modelo previamente desarrollado por terceros. Este repositorio contiene el código propio de integración y evaluación, pero no redistribuye sus pesos.

### 3.3. Recursos oficiales

Los modelos fundacionales utilizados en esta investigación fueron desarrollados por terceros.

Para reproducir la extracción de características visuales, se deben obtener sus implementaciones y pesos desde las fuentes oficiales:

- **CONCH:** [Repositorio oficial de CONCH](https://github.com/mahmoodlab/CONCH).
- **TITAN:** [Modelo TITAN en Hugging Face](https://huggingface.co/MahmoodLab/TITAN).

El acceso y uso de estos modelos debe respetar sus respectivas licencias. Sus pesos no están incluidos en este repositorio.

### 3.4. Clasificación visual y multimodal

Se distinguen dos configuraciones principales.

#### Modelo visual

Utiliza únicamente características obtenidas a partir de imágenes histopatológicas.

```text
Biopsias digitalizadas (WSI)
            |
            v
   Extracción de parches
            |
            v
       CONCH / TITAN
            |
            v
    Embedding visual
            |
            v
          PCA32
            |
            v
      Clasificador
            |
            v
       Grade Group
```

#### Modelo multimodal

Combina las características visuales con variables clínicas tabulares.

```text
   WSI histopatológica       Variables clínicas
           |                        |
           v                        v
    Embedding TITAN          Preprocesamiento
           |                        |
           v                        |
         PCA32                      |
           |                        |
           +-----------+------------+
                       |
                       v
                Fusión de datos
                       |
                       v
                  Clasificador
                       |
                       v
                  Grade Group
```

La denominación *multimodal* corresponde a la información utilizada por el clasificador final.

Un modelo fundacional puede haber sido entrenado de forma multimodal, pero un clasificador que utiliza únicamente sus embeddings visuales se considera visual en esta evaluación.

---

## 4. Conjunto de datos

### 4.1. Cohorte experimental

La evaluación consolidada utiliza **79 pacientes** con información histopatológica y clínica disponible.

Las imágenes originales corresponden a archivos WSI en formato `.svs`.

La cohorte es reducida y presenta desbalance entre los grupos de grado, por lo que los resultados deben interpretarse como evidencia exploratoria.

### 4.2. Variable objetivo

Inicialmente se trabajó con cinco Grade Groups.

Posteriormente, siguiendo las decisiones metodológicas de la investigación, se agruparon GG4 y GG5 en una única categoría.

La clasificación final considera cuatro clases:

| Clase experimental |    Pacientes |
| ------------------ | -----------: |
| GG1                |           11 |
| GG2                |           36 |
| GG3                |           14 |
| GG4 + GG5          |           18 |
| **Total**    | **79** |

Esta agrupación busca disponer de una mayor cantidad de observaciones en la categoría de mayor grado.

### 4.3. Variables clínicas

La configuración clínica principal utiliza:

- Edad al diagnóstico.
- Diagnóstico clínico, con el preprocesamiento correspondiente.

Se excluyó el número de *cores* de biopsia como predictor en la evaluación final.

Algunos experimentos históricos exploraron conjuntos de variables más amplios. Esos resultados deben distinguirse de la configuración principal, debido al posible riesgo de incorporar información relacionada directamente con la variable objetivo.

**Precaución metodológica:** antes de reutilizar variables clínicas, es necesario verificar su procedencia temporal y confirmar que estaban disponibles en el momento de predicción previsto.

Esto es especialmente relevante para evitar fugas de información (*data leakage*).

### 4.4. Privacidad y disponibilidad

Los datos clínicos, imágenes histopatológicas, embeddings individuales y predicciones identificables no se distribuyen en este repositorio.

Su acceso requiere las autorizaciones institucionales correspondientes.

Por lo tanto, el repositorio permite revisar el código y la metodología, pero la reproducción completa de los experimentos requiere disponer del conjunto de datos autorizado.

---

## 5. Estructura del repositorio

El proyecto se organiza en las siguientes carpetas principales:

```text
memoria_tdt/
│
├── README.md
├── .gitignore
│
├── scripts/
│   ├── crear_dataset_multimodal.py
│   ├── crear_dataset_fusion_multimodal.py
│   ├── procesar_titan_masivo.py
│   ├── entrenar_titan_only_pca32.py
│   ├── evaluacion_4clases_sin_cores.py
│   ├── comparar_modelos_simples_nested_4gg.py
│   ├── ablacion_clinica_4gg.py
│   ├── permutacion_clinica_4gg.py
│   ├── cerrar_experimentos.py
│   └── ...
│
├── modelo_multimodal/
│   └── src/
│       ├── dataset.py
│       ├── modelo.py
│       ├── entrenar_visual_cv.py
│       ├── entrenar_multimodal_cv.py
│       └── ...
│
└── resultados/
    └── cierre_experimental/
        └── 06_graficos/
```

Las carpetas locales `preparacion/` y `titan/` pueden existir en el entorno de trabajo, pero su contenido no se distribuye en este repositorio.

La carpeta `dashboard_memoria/` también está excluida deliberadamente.

---

## 6. Preparación de las imágenes

El flujo experimental contempla las siguientes etapas:

1. Revisión de las WSI disponibles.
2. Verificación de magnificación y resolución.
3. Detección de regiones con tejido.
4. Extracción de parches histopatológicos.
5. Obtención de características mediante CONCH.
6. Procesamiento mediante TITAN.
7. Consolidación de representaciones a nivel de caso.
8. Cruce con la información clínica autorizada.

Entre los scripts relevantes se encuentran:

```text
scripts/revisar_magnificacion.py
scripts/detectar_tejido.py
scripts/auditar_tejido.py
scripts/extraer_conch_prueba.py
scripts/procesar_titan_masivo.py
scripts/agregar_embeddings_por_caso.py
scripts/crear_dataset_fusion_multimodal.py
```

La extracción de embeddings requiere acceso a las imágenes originales, a los pesos autorizados de los modelos fundacionales y a un entorno computacional compatible.

---

## 7. Diseño experimental

### 7.1. Validación cruzada

Se utilizan cinco folds externos estratificados para evaluar los modelos sobre pacientes no utilizados durante su entrenamiento.

La estratificación busca preservar, en la medida de lo posible, la distribución de las clases.

Los procedimientos de preprocesamiento que aprenden parámetros a partir de los datos, incluyendo escalamiento y PCA, deben ajustarse exclusivamente sobre los datos de entrenamiento de cada fold.

### 7.2. Modelos evaluados

Se implementaron distintas familias de clasificadores:

- Redes neuronales con información exclusivamente visual.
- Redes neuronales con información clínica.
- Redes neuronales con fusión multimodal.
- Regresión logística.
- Máquinas de vectores de soporte (SVM).

Los experimentos clásicos de regresión logística y SVM incorporan una búsqueda interna de hiperparámetros.

### 7.3. Métricas

Las métricas principales son:

- Accuracy.
- Balanced accuracy.
- F1-macro.
- AUC multiclase, calculada mediante una estrategia One-vs-Rest.

Debido al desbalance entre clases, F1-macro y balanced accuracy son especialmente relevantes para interpretar el desempeño.

---

## 8. Resultados experimentales

Los siguientes resultados corresponden a la evaluación consolidada de **cuatro clases, sin número de cores como predictor**.

### 8.1. Redes neuronales

| Modelo                 |         Accuracy | Balanced accuracy |         F1-macro |    AUC |
| ---------------------- | ---------------: | ----------------: | ---------------: | -----: |
| Clínico enriquecido   |           0.2405 |            0.2300 |           0.2109 | 0.4989 |
| **TITAN PCA32**  | **0.4810** |  **0.4817** | **0.4683** | 0.6641 |
| Multimodal original    |           0.3418 |            0.3332 |           0.3205 | 0.6086 |
| Multimodal enriquecido |           0.3291 |            0.3727 |           0.3380 | 0.6383 |

El modelo visual basado en TITAN PCA32 obtuvo el mayor F1-macro entre las configuraciones neuronales evaluadas.

### 8.2. Regresión logística y SVM

| Modelo           | Accuracy | Balanced accuracy | F1-macro |    AUC |
| ---------------- | -------: | ----------------: | -------: | -----: |
| TITAN + LR       |   0.4051 |            0.3688 |   0.3661 | 0.6746 |
| Multimodal + LR  |   0.4051 |            0.3688 |   0.3665 | 0.6740 |
| TITAN + SVM      |   0.3544 |            0.3814 |   0.3535 | 0.5735 |
| Multimodal + SVM |   0.3544 |            0.3814 |   0.3535 | 0.5740 |

En estos experimentos, la incorporación de variables clínicas produjo cambios mínimos respecto de los clasificadores exclusivamente visuales.

### 8.3. Análisis del aporte clínico

Se realizaron experimentos de ablación y permutación para examinar cuánto influían las variables clínicas en las predicciones.

Los resultados sugieren que, bajo la configuración evaluada, el modelo dependía principalmente de las representaciones visuales.

Esto no demuestra que la información clínica carezca de valor para la clasificación prostática.

Indica que **las variables clínicas disponibles y la estrategia de integración implementada no aportaron una mejora consistente en esta cohorte**.

---

## 9. Reproducción de los experimentos

Para reproducir esta investigación se requiere acceso autorizado a las imágenes histopatológicas y a los datos clínicos, además de las implementaciones oficiales de CONCH y TITAN.

### 9.1. Datos necesarios

El procedimiento utiliza tres elementos principales:

- **Imágenes WSI:** biopsias histopatológicas digitalizadas.
- **Variables clínicas:** información tabular asociada a cada paciente.
- **Etiquetas Grade Group:** clasificación de referencia utilizada para entrenar y evaluar los modelos.

Las imágenes y los datos clínicos deben estar vinculados mediante identificadores de caso.

Estos datos no se incluyen en el repositorio por razones de privacidad.

### 9.2. Etapas de ejecución

El proyecto se organiza en cuatro etapas:

| Etapa                 | Descripción                                                       | Código principal                                                                               |
| --------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| 1. Preparación       | Revisar imágenes, detectar tejido y preparar las etiquetas.       | `scripts/detectar_tejido.py`, `scripts/crear_target_grade_group.py`                         |
| 2. Extracción visual | Obtener representaciones histopatológicas mediante CONCH y TITAN. | `scripts/procesar_titan_masivo.py`                                                            |
| 3. Integración       | Relacionar embeddings visuales y variables clínicas.              | `scripts/crear_dataset_fusion_multimodal.py`                                                  |
| 4. Evaluación        | Entrenar y comparar clasificadores visuales y multimodales.        | `scripts/evaluacion_4clases_sin_cores.py`, `scripts/comparar_modelos_simples_nested_4gg.py` |

Los scripts corresponden a las implementaciones desarrolladas durante la investigación.

Antes de reutilizarlos con un nuevo conjunto de datos, se deben revisar sus entradas y adaptar las referencias a los archivos correspondientes.

### 9.3. Experimentos complementarios

Se incluyen implementaciones para analizar el aporte de las variables clínicas:

- `scripts/ablacion_clinica_4gg.py`: análisis de ablación clínica.
- `scripts/permutacion_clinica_4gg.py`: análisis de importancia mediante permutación.

El script de permutación presenta una inconsistencia conocida en el registro final por fold, que debe revisarse antes de reutilizar ese resumen.

Esto no afecta los resultados principales de permutación y las predicciones OOF obtenidas en la ejecución original.

### 9.4. Consideraciones para reproducir los resultados

Para comparar nuevos experimentos con los resultados presentados en este trabajo, es importante mantener:

- La misma definición de las cuatro clases, agrupando GG4 y GG5.
- La exclusión del número de cores como predictor.
- La separación de pacientes entre entrenamiento y evaluación.
- El ajuste del escalamiento y PCA exclusivamente sobre los datos de entrenamiento.
- El protocolo de cinco folds externos estratificados.
- Las mismas métricas de evaluación.

La reproducción exacta requiere recuperar los datos autorizados y verificar las dependencias utilizadas por los scripts.

---

## 10. Limitaciones

Las principales limitaciones de la investigación son:

**Tamaño de muestra:** la cohorte contiene 79 pacientes, lo que limita la precisión de las estimaciones y la capacidad de generalización.

**Desbalance de clases:** la distribución de los Grade Groups no es uniforme.

**Información clínica limitada:** las variables disponibles pueden no capturar toda la información necesaria para complementar las representaciones histopatológicas.

**Riesgo de fuga de información:** algunas variables exploradas en experimentos secundarios pueden contener información posterior o estrechamente relacionada con el diagnóstico histopatológico.

**Validación interna:** los resultados corresponden a evaluaciones dentro de la cohorte disponible; no constituyen una validación clínica externa.

**Dependencia de datos restringidos:** la reproducción completa requiere acceso institucional a los datos originales.

---

## 11. Continuación de la investigación

Este proyecto está organizado para facilitar su ampliación por otros estudiantes.

### 11.1. Reproducción del baseline

Antes de incorporar nuevas arquitecturas, se recomienda reproducir los resultados finales de cuatro clases y verificar que se mantienen los mismos criterios de inclusión, etiquetas, particiones y métricas.

### 11.2. Comparación con otros modelos fundacionales

Una línea de continuación es comparar las representaciones de TITAN con las de modelos fundacionales posteriores, como PRISM2.

Para realizar una comparación controlada se recomienda:

- Mantener los mismos 79 pacientes, siempre que exista información suficiente para ambos modelos.
- Conservar las cuatro clases experimentales.
- Utilizar las mismas particiones de validación cruzada.
- Mantener las mismas variables clínicas.
- Ajustar PCA y otros transformadores exclusivamente con datos de entrenamiento.
- Evaluar los modelos mediante las mismas métricas.
- Documentar las diferencias inevitables entre los procedimientos de extracción visual de cada modelo.

La extracción de embeddings de PRISM2 requiere seguir su implementación oficial y respetar las condiciones de acceso y licencia.

**Estado actual:** la comparación con PRISM2 es una línea de trabajo propuesta, no un resultado experimental consolidado de este repositorio.

### 11.3. Otras líneas futuras

Se recomienda investigar:

- Cohortes más grandes y balanceadas.
- Variables clínicas disponibles antes del diagnóstico histopatológico.
- Estrategias alternativas de fusión multimodal.
- Métodos de calibración y estimación de incertidumbre.
- Interpretabilidad de las predicciones.
- Validación en datos externos, previa autorización institucional.

---

## 12. Consideraciones éticas y licencias

Este repositorio se destina exclusivamente a investigación académica.

Los datos de pacientes deben mantenerse en los sistemas institucionales autorizados.

El código propio de esta investigación no implica derechos de redistribución sobre los modelos fundacionales utilizados.

Los usuarios que deseen reproducir o ampliar los experimentos deben consultar las licencias originales de TITAN, CONCH y cualquier otro modelo incorporado.

No se permite interpretar las predicciones experimentales como diagnósticos clínicos ni utilizarlas para orientar decisiones sobre pacientes.

---

## 13. Orientación para el siguiente memorista

Se recomienda comenzar en el siguiente orden:

1. Leer este README para comprender el alcance y las decisiones metodológicas.
2. Revisar `modelo_multimodal/src/` para conocer las arquitecturas iniciales.
3. Revisar `scripts/evaluacion_4clases_sin_cores.py` para identificar la evaluación neuronal final.
4. Revisar `scripts/comparar_modelos_simples_nested_4gg.py` para comprender la comparación con clasificadores clásicos.
5. Estudiar los gráficos agregados de `resultados/cierre_experimental/06_graficos/`.
6. Obtener acceso institucional a los datos antes de intentar reproducir los experimentos.
7. Confirmar las dependencias, rutas y particiones utilizadas.
8. Crear experimentos nuevos en directorios separados, sin sobrescribir los resultados originales.

El propósito de este repositorio es preservar tanto los avances como las decisiones y limitaciones de la investigación, de manera que futuros trabajos puedan construir sobre una base documentada.

---

**Contacto académico:** a través de la Universidad de los Andes y los canales institucionales correspondientes.

**Última actualización:** noviembre de 2026.
