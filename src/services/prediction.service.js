const ort = require("onnxruntime-node");
const path = require("path");
const fs = require("fs");
const Prediction = require("../models/prediction.model"); // Ajusta el nombre si tu archivo se llama distinto

// Rutas de los archivos del modelo
const modelPath = path.join(
    __dirname, "../../modelo/modelo.onnx"
);

const normPath = path.join(
    __dirname, "../../modelo/normalizacion.json"
);

// Cargar parámetros de normalización
const norm = JSON.parse(
    fs.readFileSync(normPath, "utf8")
);

let session;

// Inicializar el modelo
async function initModel() {
    session = await ort.InferenceSession.create(modelPath);
    console.log("Modelo ONNX cargado correctamente");
}

// Obtener nombres de las características
function getFeatures() {
    return norm.features;
}

// Realizar predicción y guardarla en MongoDB
async function predict(features, meta = {}) {

    // Comprobar que el modelo esté cargado
    if (!session) {
        const error = new Error("El modelo ONNX no está inicializado");
        error.status = 503;
        throw error;
    }

    // Validar entrada
    if (
        !Array.isArray(features) ||
        features.length !== norm.mean.length ||
        !features.every(v =>
            typeof v === "number" && Number.isFinite(v)
        )
    ) {
        const error = new Error(
            `Se esperan ${norm.mean.length} valores numéricos`
        );

        error.status = 400;
        throw error;
    }

    // Iniciar medición del tiempo
    const inicio = performance.now();

    // Normalizar las entradas
    const datos = features.map((valor, i) =>
        (valor - norm.mean[i]) / norm.scale[i]
    );

    // Construir tensor de entrada
    const tensor = new ort.Tensor(
        "float32",
        Float32Array.from(datos),
        [1, datos.length]
    );

    // Ejecutar inferencia
    const resultado = await session.run({
        [session.inputNames[0]]: tensor
    });

    // Calcular latencia
    const latencyMs = Number(
        (performance.now() - inicio).toFixed(2)
    );

    const prediction = Number(resultado[session.outputNames[0]].data[0]);

    // Guardar en MongoDB (creará la colección "predictions")
    const safeMeta = meta || {};
    const saved = await Prediction.create({
        dataId: safeMeta.dataId,
        features,
        prediction,
        featureCount: features.length,
        source: safeMeta.source || "unknown",
        correlationId: safeMeta.correlationId,
        latencyMs
    });

    // Devolver los valores con predictionId y timestamp
    return {
        predictionId: saved._id.toString(),
        prediction: saved.prediction,
        timestamp: saved.createdAt.toISOString(),
        latencyMs: saved.latencyMs
    };
}

// Comprobar si el modelo ONNX está cargado
function isReady() {
    return Boolean(session);
}

// Obtener versión del modelo
function getModelVersion() {
    return "v1.0";
}

module.exports = {
    initModel,
    getFeatures,
    predict,
    isReady,
    getModelVersion
};