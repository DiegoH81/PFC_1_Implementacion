# PFC1 – SEP-DeepONet vs DMD-DeepONet

Proyecto final para el curso de **Proyecto de Fin de Carrera 1 (PFC1)**, enfocado en la implementación y comparación de dos arquitecturas de Operator Learning aplicadas a la resolución de la ecuación del calor 2D.

**Realizado por:** Diego Hidalgo

## Modelos implementados

- **SEP-DeepONet:** modelo *Physics-Informed* que aprende mediante el residuo de la ecuación diferencial, las condiciones iniciales y de borde, sin utilizar datos de soluciones.
- **DMD-DeepONet:** modelo basado en datos que incorpora DMD.

![Comparación de modelos](OUTPUT_COMPARISON/figs/fig_modelos.png)

## Metodología

1. **Réplica:** implementación de ambos modelos en sus escenarios originales.
2. **Escenario común:** definición de un problema y conjunto de evaluación compartidos para comparar ambas arquitecturas.
3. **Experimentación:** barridos de hiperparámetros para identificar las mejores configuraciones.
4. **Evaluación:** comparación mediante error L2 relativo, MSE y violación de los límites físicos.
5. **Visualización:** generación de gráficas y tablas comparativas.

## Resultados

Error L2 relativo promedio en el tiempo final para los tres materiales:

| Material | SEP (Pc=50) | DMD (k=30) |
|---|---:|---:|
| Inox 304 | **0.002** | 0.038 |
| Aire (300 K) | **0.002** | 0.029 |
| Cobre | **0.030** | 0.091 |

## Conclusiones

- SEP-DeepONet obtuvo un menor error que DMD-DeepONet en el escenario evaluado, a pesar de no utilizar datos de soluciones durante el entrenamiento.
- Ambos modelos presentaron mayores errores para el cobre, debido a su mayor difusividad térmica.
- En DMD-DeepONet, incrementar el número de snapshots de 10 a 30 mejoró considerablemente las predicciones.

## Estructura del proyecto

- `models/`: arquitecturas SEP-DeepONet y DMD-DeepONet.
- `replication/`: reproducción de los modelos originales.
- `comparison/`: experimentos, barridos de hiperparámetros y visualizaciones.
- `utils/`: ecuaciones, escenarios, métricas y herramientas auxiliares.
- `OUTPUT_REPLICA/`: resultados de las réplicas.
- `OUTPUT_COMPARISON/`: resultados, pesos, logs y figuras de los experimentos comparativos.

## Ejecución

Instalar las dependencias:

```bash
pip install torch numpy pandas matplotlib pydmd
```

Ejecutar las réplicas:

```bash
python -m replication.SEP_DeepONet
python -m replication.DMD_DeepONet
```

Ejecutar los experimentos comparativos:

```bash
python -m comparison.SEP_DeepONet
python -m comparison.DMD_DeepONet
```

Generar las visualizaciones:

```bash
python -m comparison.visualize
```