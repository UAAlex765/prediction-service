const mongoose = require("mongoose");

const PredictionSchema = new mongoose.Schema(
  {
    dataId: { type: String },
    features: { type: [Number], required: true },
    prediction: { type: Number, required: true },
    featureCount: { type: Number, required: true },
    source: { type: String, default: "unknown" },
    correlationId: { type: String },
    latencyMs: { type: Number, required: true }
  },
  { timestamps: true }
);

module.exports = mongoose.model("Prediction", PredictionSchema);