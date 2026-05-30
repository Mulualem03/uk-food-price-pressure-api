I just shipped an end-to-end machine learning pipeline from public UK inflation data to a live, callable API.

The problem: food price pressure affects households, food banks, charities, and councils. But raw inflation tables are not always easy to turn into practical planning signals.

What I built:

• Collected real UK food price index data from the Office for National Statistics
• Trained time-series ML models to predict short-term pressure in essential food categories
• Compared a baseline model with tree-based models using MAE, RMSE, and MAPE
• Added public-good outputs: risk level, charity planning signal, and household impact example
• Wrapped the model in a FastAPI endpoint with automatic Swagger docs
• Saved model metadata for versioning and reproducibility
• Added a Hugging Face upload script for model versioning
• Deployed-ready API configuration for Render
• Built a Streamlit demo UI so non-technical users can try it
• Added tests, Docker support, and GitHub Actions CI

This was a deliberate exercise in making ML production-ready.

The model is only one part of the product. The bigger challenge is turning the model into something usable: a reliable API, clear documentation, validation, testing, deployment, monitoring, and plain-English outputs that people can act on.

It is a first version, but it works.

Next iteration:
• regional food affordability indicators
• fuel and wholesale commodity features
• SHAP explanations
• prediction intervals
• monthly automated retraining after ONS releases

If you are working on data-driven public-good projects, food security, local government analytics, or practical MLOps, I would like to connect.
