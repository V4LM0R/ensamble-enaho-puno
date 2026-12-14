# Modelos de ensamble: informalidad laboral en Puno (ENAHO 2023)

Autor: Mamani Fernandez, Russbel Rimualdy · Universidad Nacional del Altiplano (UNAP), Facultad de Ingeniería Estadística e Informática

Proyecto del tema **Modelos de ensamble**: se predice si un trabajador ocupado de Puno tiene empleo
informal (`OCUPINF` del INEI) y se comparan modelos base (árbol, regresión logística) con ensambles
(Bagging, Random Forest, AdaBoost, Gradient Boosting, HistGradientBoosting, Voting y Stacking).

## Datos

- Fuente: INEI, Encuesta Nacional de Hogares (ENAHO) 2023, *Condiciones de Vida y Pobreza*, módulo 500 (Empleo e Ingresos).
  Portal: https://proyectos.inei.gob.pe/microdatos/
- `data/raw/puno_enaho2023_modulo500.csv`: microdatos del módulo 500 filtrados a Puno (UBIGEO que empieza con 21).
- `data/raw/906-Ficha.pdf`: ficha del módulo.
- `data/processed/enaho_puno_informalidad.csv`: variables finales para el modelado.

## Cómo reproducir

```bash
pip install -r requirements.txt
python src/01_carga_limpieza.py   # carga, filtro de Puno, variables
python src/02_eda.py              # análisis exploratorio
python src/03_modelos.py          # modelos con validación cruzada (tarda unos minutos)
python src/04_comparacion.py      # comparación, importancia y matriz de confusión
python src/05_sensibilidad.py     # sensibilidad quitando variables
```

Las figuras quedan en `figures/` y las tablas en `results/`. Cada script se puede ejecutar también desde Positron
(las ventanas de gráficos se cierran para continuar si se corre desde la terminal).

Opcional: para rehacer el filtro desde el archivo nacional, descarga el módulo 500 (CSV) del portal del INEI,
guárdalo en `data/raw/` con un nombre que termine en `-500.csv` (por ejemplo `Enaho01a-2023-500.csv`) y corre el paso 1.

## Metodología

1. Muestra: 2595 personas de Puno en el módulo 500; 1847 ocupados con informalidad definida (90.2 % informales).
2. Variables: edad, sexo, nivel educativo, estado civil, categoría ocupacional, sector (CIIU), horas de trabajo, estrato e ingreso (log).
   Se excluyen las variables que definen la informalidad (tamaño de empresa, seguro de salud, contrato, registro de la empresa).
3. Partición 75/25 estratificada, semilla 42. Validación cruzada de 5 particiones sobre el conjunto de entrenamiento.
4. Por el desbalance de clases se usa `class_weight="balanced"` donde el modelo lo permite y se reportan AUC, balanced accuracy y F1 de la clase formal (la accuracy sola engaña).

## Resultados (test, AUC)

Ver `results/resultados_modelos.csv`. Resumen de la corrida final: Voting 0.950, Random Forest 0.949, Stacking 0.948,
regresión logística 0.941, árbol de decisión 0.909.

- Los ensambles mejoran claramente al árbol individual, pero la ventaja sobre la regresión logística es pequeña y las diferencias entre los mejores ensambles están dentro del ruido (45 formales en el test).
- AdaBoost, Gradient Boosting y Stacking, sin pesos de clase, tienen buen AUC pero detectan mal a los formales con el umbral de 0.5.
- Sensibilidad (`results/sensibilidad.csv`): sin categoría ocupacional ni sector el AUC baja entre 0.02 y 0.03; sin esas dos y sin ingreso baja entre 0.04 y 0.05, pero se mantiene alrededor de 0.88–0.91.

## Limitaciones

- Muestra pequeña de formales; el orden entre ensambles no es concluyente.
- La categoría ocupacional y el sector están ligados a cómo el INEI construye la informalidad.
- Al principio solo se usaba el ingreso de dependientes (`I524A1`): faltaba en el 75 % de los informales y el modelo aprovechaba esa ausencia. Se completó con el ingreso de independientes (`I530A`), y los faltantes bajaron a 17.8 % entre informales.
- Los resultados son de un solo año y una sola partición de prueba.
