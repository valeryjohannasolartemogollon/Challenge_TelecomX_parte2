# Challenge_TelecomX_parte2

## Descripción
Este proyecto se enfoca en el análisis y la predicción de la cancelación de clientes (Churn). Utiliza un conjunto de datos preprocesado (`datos_tratados.csv`) que ya ha pasado por fases de limpieza, transformación de variables y codificación. 
El objetivo principal es identificar los factores clave que influyen en la decisión de un cliente de cancelar el servicio y desarrollar modelos predictivos para anticipar este comportamiento.

## Objetivo del Proyecto

El objetivo de este proyecto es triple:

1.  **Análisis Exploratorio de Datos (EDA):** Entender la estructura del conjunto de datos, identificar patrones y relaciones entre las variables, y detectar posibles desbalances de clases en la variable objetivo.
2.  **Modelado Predictivo:** Entrenar y evaluar diferentes modelos de Machine Learning (Regresión Logística y Random Forest) para predecir la probabilidad de que un cliente cancele su servicio.
3.  **Identificación de Factores Clave y Estrategias de Retención:** Determinar qué variables son las más influyentes en la cancelación de clientes según los modelos entrenados y, basándose en estos hallazgos, proponer estrategias de retención concretas y accionables para la empresa.

## Instalación

Para ejecutar este notebook, necesitarás tener Python instalado junto con las siguientes librerías. Puedes instalarlas usando `pip`:

```bash
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn
```

## Uso

1.  Asegúrate de tener el archivo `datos_tratados.csv` en el directorio `/content/`.
2.  Ejecuta las celdas del notebook secuencialmente para realizar el preprocesamiento de datos, el balanceo de clases, el escalado, el entrenamiento de modelos, la evaluación y el análisis de la importancia de las variables.
3.  Revisa los resultados de la evaluación de los modelos y las interpretaciones de los factores clave para entender las causas de la cancelación.
4.  Consulta la sección de "Propuesta de Estrategias de Retención" para ver las recomendaciones basadas en el análisis.

### Comparación y Síntesis de Factores Clave

Al analizar las variables más influyentes identificadas por ambos modelos, Regresión Logística y Random Forest, podemos obtener una visión más completa de los factores que impulsan la cancelación (Churn).

#### Variables Consistentemente Influyentes (Ambos Modelos):

Ambos modelos concuerdan en la alta importancia de las siguientes variables para predecir el Churn:

*   **tenure (Antigüedad del Cliente):** Es la característica más influyente en el Random Forest (importancia de 0.114) y tiene un coeficiente negativo significativo en la Regresión Logística (-1.6729). Esto indica que a mayor antigüedad del cliente, menor es la probabilidad de Churn. Los clientes más recientes son, por tanto, más propensos a cancelar.
*   **Charges.Total (Gasto Total) y Charges.Monthly (Cargo Mensual):** Ambas variables tienen una alta importancia en Random Forest (0.112 y 0.102, respectivamente) y coeficientes positivos en Regresión Logística (1.2787 y 1.3983). Esto sugiere que clientes con menores gastos totales acumulados o con cargos mensuales más altos (que pueden percibirse como excesivos) tienen mayor probabilidad de Churn. La correlación entre estas dos es alta, como se observó previamente.
*   **Contract_two year (Contrato de dos años):** Esta variable es muy importante en ambos modelos. En Random Forest tiene una importancia de 0.070, y en Regresión Logística, un coeficiente negativo fuerte (-2.2730). Esto es intuitivo, ya que un compromiso a largo plazo reduce la probabilidad de cancelación.
*   **OnlineSecurity y TechSupport:** Estos servicios tienen una importancia considerable en Random Forest (0.060 y 0.044) y coeficientes negativos en Regresión Logística (0.5404 y 0.4632 si se interpreta la magnitud, aunque el signo es positivo si se interpreta desde la perspectiva de que la *ausencia* de seguridad/soporte es la que impacta el churn). Es crucial notar que la codificación de estas variables como 0/1 (no/sí) o su interacción con InternetService_no puede influir en la interpretación directa del signo. Generalmente, la presencia de estos servicios se asocia con una menor propensión al Churn.
*   **InternetService_fiber optic (Servicio de Internet Fibra Óptica):** Importante en Random Forest (0.031) y con un coeficiente negativo en Regresión Logística (-1.7772). Esto puede ser contra-intuitivo si se espera que una conexión más rápida retenga clientes. Sin embargo, podría indicar que los clientes con fibra óptica tienen más opciones o son más exigentes, o que el costo asociado a la fibra óptica puede ser un factor de disuasión. También es posible que el efecto esté capturando alguna interacción compleja.

#### Diferencias Notables en la Importancia de Variables:

*   **PhoneService:** La Regresión Logística le asigna un coeficiente extremadamente alto (-3.8518), lo que la convierte en la variable más influyente por su magnitud. Sin embargo, Random Forest la clasifica como de muy baja importancia (0.006). Esta gran discrepancia podría deberse a que `PhoneService` es un predictor muy fuerte en el modelo lineal, quizás como un supresor o debido a una multicolinealidad con otras variables no lineales, mientras que el modelo de árboles la usa de manera diferente en sus divisiones.
*   **Num_Servicios_Contratados:** Este es el segundo coeficiente más alto en Regresión Logística (-2.5801), indicando que más servicios contratados significan menos Churn. Random Forest también lo considera importante (0.030), pero no tan primordial como en la Regresión Logística.
*   **MultipleLines_no phone service:** Un coeficiente alto en Regresión Logística (-1.6713) pero baja importancia en Random Forest (0.0039). Esto puede reflejar la forma en que la Regresión Logística penaliza fuertemente la ausencia de servicio telefónico en el contexto de otras variables, mientras que Random Forest encuentra otros splits más discriminatorios.
*   **InternetService_no:** Coeficiente positivo significativo en Regresión Logística (1.5215), indicando que no tener servicio de internet aumenta el Churn. Random Forest le da una importancia de 0.028, lo que es considerable pero no tan dominante como en el modelo lineal.

#### Conclusión Integral:

La **antigüedad del cliente (`tenure`)** y los **patrones de gasto (`Charges.Monthly`, `Charges.Total`)** son, sin duda, los predictores más robustos del Churn, consistentemente importantes en ambos enfoques. Los **compromisos contractuales a largo plazo (`Contract_two year`)** también son un factor clave de retención.

Las diferencias observadas resaltan cómo los modelos lineales (Regresión Logística) y los modelos basados en árboles (Random Forest) capturan las relaciones de manera distinta. La Regresión Logística puede asignar coeficientes muy altos a variables que, aunque predicen bien en un contexto lineal, pueden estar interactuando de formas complejas con otras. Random Forest, al ser un modelo no lineal, maneja mejor las interacciones y no linealidades, lo que a veces se traduce en una distribución de importancia más equitativa entre las variables.

Para una intervención efectiva, sería recomendable centrarse en los clientes con baja antigüedad, aquellos con cargos mensuales elevados y sin contratos de larga duración. Además, entender por qué los clientes con fibra óptica o sin servicios adicionales pueden ser propensos al Churn requiere una investigación más profunda, posiblemente explorando interacciones específicas entre estas variables.


## Propuesta de Estrategias de Retención

Basándonos en los factores clave identificados por los modelos de Regresión Logística y Random Forest, a continuación, se proponen estrategias de retención de clientes concretas y accionables:

### Factores Clave Prioritarios (Ambos Modelos):

Ambos modelos coinciden en la alta importancia de las siguientes variables:

*   **Antigüedad (tenure):** Clientes con menor antigüedad son significativamente más propensos a la cancelación.
*   **Gasto (Charges.Monthly, Charges.Total):** Patrones de gasto, especialmente los cargos mensuales y el gasto total acumulado.
*   **Tipo de Contrato (Contract_two year, Contract_one year):** Los contratos de dos años son un fuerte factor de retención, mientras que los de un año también son importantes.
*   **Servicios Específicos (OnlineSecurity, TechSupport):** La presencia de estos servicios reduce la probabilidad de Churn.
*   **Tipo de Servicio de Internet (InternetService_fiber optic, InternetService_no):** La fibra óptica está asociada con un mayor Churn en algunos contextos, mientras que no tener internet es un riesgo.

### Estrategias de Retención Específicas:

1.  **Para Clientes con Baja Antigüedad (High-Risk New Customers):**
    *   **Programas de Bienvenida y Onboarding:** Implementar un programa robusto de onboarding durante los primeros 3-6 meses. Incluir llamadas de seguimiento proactivas, tutoriales personalizados y ofertas exclusivas para nuevos clientes.
    *   **Ofertas de Compromiso Temprano:** Ofrecer incentivos para firmar contratos de mayor duración (ej., descuentos en los primeros 6 meses al comprometerse a un año o dos) desde el principio.
    *   **Monitoreo Proactivo:** Identificar y monitorear activamente a los clientes en los primeros meses, prestando especial atención a aquellos que muestran signos de insatisfacción o problemas con el servicio.

2.  **Para Clientes con Altos Cargos Mensuales (Managing High Spenders):**
    *   **Análisis de Valor Percibido:** Evaluar si los clientes con altos cargos mensuales perciben un valor proporcional a lo que pagan. Podría ser un indicador de sobrecarga o insatisfacción con el precio.
    *   **Revisión de Planes y Servicios:** Ofrecer revisiones anuales de los planes para asegurar que están optimizados para sus necesidades, y potencialmente ofrecer paquetes con descuento que incluyan servicios adicionales relevantes (basado en `Num_Servicios_Contratados`).
    *   **Recompensas por Lealtad:** Implementar un programa de recompensas escalonado donde los clientes con mayores gastos mensuales reciban beneficios exclusivos (ej., mejor soporte, acceso anticipado a nuevas funciones, descuentos). Estas recompensas pueden ser por la permanencia del cliente.

3.  **Para Clientes sin Contratos de Larga Duración (Converting Month-to-Month):**
    *   **Incentivos para Contratos Anuales/Bianuales:** Ofrecer descuentos significativos en la tarifa mensual o servicios adicionales gratuitos a cambio de firmar un contrato a largo plazo (1 o 2 años).
    *   **Comunicación de Beneficios a Largo Plazo:** Destacar la estabilidad, los precios garantizados y los beneficios adicionales (ej., mejoras de equipo, soporte prioritario) que conlleva un contrato más largo.
    *   **Automatización de Renovación:** Para contratos de un año que se acercan al vencimiento, iniciar una comunicación proactiva con ofertas de renovación atractivas antes de que el cliente pase a un plan mes a mes.

### Matices y Consideraciones Adicionales (Basado en Diferencias de Modelos):

*   **`PhoneService` (Regresión Logística - Coeficiente Negativo Fuerte):** La regresión logística sugirió que tener el servicio telefónico está fuertemente asociado con una *menor* probabilidad de Churn. Aunque el Random Forest le dio menor importancia, esto puede indicar que el servicio telefónico es una característica fundamental de un cliente estable. Asegurarse de que el servicio telefónico sea robusto y satisfaga las expectativas es crucial.
*   **`Num_Servicios_Contratados` (Regresión Logística - Coeficiente Negativo Fuerte):** Más servicios contratados se asocian con menor Churn. Esto sugiere que fomentar la venta cruzada o la adopción de más servicios puede ser una estrategia de retención efectiva. Los clientes con más integración en la plataforma son más difíciles de irse.
*   **`InternetService_fiber optic` (Regresión Logística - Coeficiente Negativo Inesperado, RF - Importancia Moderada):** El coeficiente negativo en Regresión Logística es contraintuitivo si se correlaciona positivamente con Churn en análisis univariado. Esto podría ser debido a interacciones con otras variables. Podría significar que la fibra óptica por sí misma no es un problema, sino que los clientes de fibra óptica que *no tienen* seguridad o soporte técnico, o que tienen altos cargos mensuales, son el grupo de riesgo. Se requiere una investigación más profunda para entender la causa raíz del Churn entre los usuarios de fibra óptica; podría ser la calidad del servicio, el precio en relación con la competencia, o la falta de servicios complementarios.
*   **`InternetService_no` (Regresión Logística - Coeficiente Positivo Fuerte):** No tener servicio de internet aumenta el Churn. Esto destaca que los clientes que solo usan servicios telefónicos pueden ser menos 'atados' a la empresa. Podrían ser un objetivo para ofertas de paquetes de internet asequibles.

### Estrategias Generales de Retención:

*   **Mejora Continua de la Satisfacción del Cliente:** Utilizar encuestas de satisfacción (NPS, CSAT) y canales de feedback para identificar puntos de dolor y mejorar la experiencia del cliente. Un servicio al cliente excelente y una rápida resolución de problemas son fundamentales.
*   **Programas de Fidelización (Loyalty Programs):** Crear un sistema de puntos, niveles o recompensas que motive a los clientes a permanecer y a aumentar su engagement con la marca. Esto podría incluir descuentos escalonados, acceso a eventos exclusivos o beneficios premium.
*   **Ofertas y Comunicaciones Personalizadas:** Utilizar los datos del cliente (historial de uso, preferencias, demografía) para enviar ofertas, recomendaciones y comunicaciones que sean altamente relevantes para cada segmento de cliente. Esto crea un sentido de valor individual y reduce la probabilidad de que el cliente se sienta como "uno más".
*   **Anticipación de la Insatisfacción:** Desarrollar modelos predictivos (como los que se han entrenado) para identificar a los clientes con alta probabilidad de Churn antes de que decidan irse, y lanzar intervenciones dirigidas (ej., ofertas especiales, contacto proactivo del servicio al cliente).

Estas estrategias combinan el conocimiento derivado de los modelos predictivos con las mejores prácticas de retención de clientes, proporcionando un marco sólido para reducir la tasa de cancelación.
