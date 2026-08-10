let session = null;

// Exact normalization stats printed directly from PyTorch notebook
const X_MEAN = [3201.2978515625, 3.9764482975006104, 1.6105316877365112, 0.39993566274642944, 0.14291200041770935, 0.14273867011070251, 0.14284899830818176, 0.14269033074378967, 0.14302366971969604, 0.14281333982944489];
const X_STD  = [1616.69580078125, 1.3821110725402832, 0.7866449356079102, 0.4898848831653595, 0.3499831557273865, 0.34980618953704834, 0.34991884231567383, 0.3497568368911743, 0.35009703040122986, 0.34988245368003845];
const Y_MEAN = 38330436.0;
const Y_STD  = 52994324.0;

// UI Range Slider Listener
const sqftInput = document.getElementById('sqft');
const sqftVal = document.getElementById('sqft-val');

if (sqftInput && sqftVal) {
  sqftInput.addEventListener('input', (e) => {
    sqftVal.innerText = `${parseInt(e.target.value).toLocaleString()} SqFt`;
  });
}

// Load ONNX Model
async function initONNX() {
  try {
    session = await ort.InferenceSession.create('./house_model.onnx');
    console.log("ONNX Real Estate Model Loaded Successfully");
  } catch (e) {
    console.error("Failed to load ONNX model:", e);
  }
}
initONNX();

// Format Currency into Lakhs / Crores
function formatINR(val) {
  if (val >= 10000000) {
    return `₹ ${(val / 10000000).toFixed(2)} Cr`;
  } else if (val >= 100000) {
    return `₹ ${(val / 100000).toFixed(2)} Lakhs`;
  }
  return `₹ ${Math.round(val).toLocaleString('en-IN')}`;
}

// Run Inference
document.getElementById('predict-btn').addEventListener('click', async () => {
  if (!session) {
    alert("Model is loading, please wait...");
    return;
  }

  const sqft     = parseFloat(document.getElementById('sqft').value);
  const bedrooms = parseFloat(document.getElementById('bedrooms').value);
  const floors   = parseFloat(document.getElementById('floors').value);
  const roadSide = parseFloat(document.getElementById('road_side').value);
  const selectedLocality = document.getElementById('locality').value;

  // Build 10-feature vector matching feature_cols order:
  // ['House_Size_SqFt', 'Bedrooms', 'Floors', 'Road_Side', 'Locality_Kalyani', 'Locality_Kanhauli', 'Locality_Mithanpura', 'Locality_Motijheel', 'Locality_Sabhapur', 'Locality_Sherpur']
  const rawInputs = [
    sqft,
    bedrooms,
    floors,
    roadSide,
    selectedLocality === 'Kalyani' ? 1.0 : 0.0,
    selectedLocality === 'Kanhauli' ? 1.0 : 0.0,
    selectedLocality === 'Mithanpura' ? 1.0 : 0.0,
    selectedLocality === 'Motijheel' ? 1.0 : 0.0,
    selectedLocality === 'Sabhapur' ? 1.0 : 0.0,
    selectedLocality === 'Sherpur' ? 1.0 : 0.0,
  ];

  // Normalize Inputs: (X - mean) / std
  const normalizedInputs = new Float32Array(10);
  for (let i = 0; i < 10; i++) {
    normalizedInputs[i] = (rawInputs[i] - X_MEAN[i]) / (X_STD[i] + 1e-8);
  }

  // Construct Tensor [1, 10]
  const inputTensor = new ort.Tensor('float32', normalizedInputs, [1, 10]);

  // Execute ONNX Model
  const results = await session.run({ input: inputTensor });
  const rawOutput = results.output.data[0];

  // Un-normalize Output Price: (y_norm * y_std) + y_mean
  let estimatedPrice = (rawOutput * Y_STD) + Y_MEAN;
  if (estimatedPrice < 300000) estimatedPrice = 300000; // Realistic price floor

  // Update UI Output
  document.getElementById('price-output').innerText = formatINR(estimatedPrice);
  document.getElementById('price-sub').innerText = `Estimated Raw Value: ₹ ${Math.round(estimatedPrice).toLocaleString('en-IN')}`;
});