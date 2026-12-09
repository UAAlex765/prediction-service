const predictionService = require("../services/prediction.service");

function health(req, res) {
  res.status(200).json({
    status: "ok",
    service: "prediction-service"
  });
}

function ready(req, res) {
  const modelVersion = predictionService.getModelVersion();

  if (predictionService.isReady()) {
    return res.status(200).json({
      ready: true,
      modelVersion
    });
  }

  return res.status(503).json({
    ready: false,
    modelVersion,
    message: "Model is not ready"
  });
}

function getFeatures(req, res) {
  res.status(200).json({
    features: predictionService.getFeatures()
  });
}

async function predict(req, res) {
  try {
    const { features, meta } = req.body || {};
    const result = await predictionService.predict(features, meta);
    res.status(201).json(result);
  } catch (error) {
    console.error(error);
    const status = error.status || 500;
    res.status(status).json({
      error:
        status === 400 || status === 503
          ? error.message
          : "Error al ejecutar la predicción"
    });
  }
}

module.exports = {
  health,
  ready,
  getFeatures,
  predict
};