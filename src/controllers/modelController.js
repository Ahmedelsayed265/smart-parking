import path from "path";
import Jimp from "jimp";
import * as ort from "onnxruntime-node";
import { fileURLToPath } from "url";
import { dirname } from "path";
import { ParkingService } from "../services/parkingService.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

let session;

// ✅ Load ONNX model once
(async () => {
  try {
    const modelPath = path.join(process.cwd(), "best.onnx");
    console.log("🧩 Loading model from:", modelPath);

    session = await ort.InferenceSession.create(modelPath);
    console.log("✅ ONNX model loaded successfully");
  } catch (error) {
    console.error("❌ Error loading model:", error);
  }
})();

// 🅿️ Parking box structures
class ParkingBoxes {
  constructor(parkingBoxes) {
    this.parkingBoxes = parkingBoxes;
  }

  getParkingBoxes() {
    return this.parkingBoxes;
  }
}

class ParkingBox {
  constructor(label, x1, y1, x2, y2) {
    this.label = label;
    this.x1 = x1;
    this.y1 = y1;
    this.x2 = x2;
    this.y2 = y2;
  }

  getLabel() { return this.label; }
  getX1() { return this.x1; }
  getY1() { return this.y1; }
  getX2() { return this.x2; }
  getY2() { return this.y2; }
}

class Detection {
  constructor(x1, y1, x2, y2, confidence, label) {
    this.x1 = x1;
    this.y1 = y1;
    this.x2 = x2;
    this.y2 = y2;
    this.confidence = confidence;
    this.label = label;
  }

  getX1() { return this.x1; }
  getY1() { return this.y1; }
  getX2() { return this.x2; }
  getY2() { return this.y2; }
  getConfidence() { return this.confidence; }
}

// ✅ Improved intersection check - more sensitive to detect cars
function doesIntersect(parkingBox, detection) {
  const x_left = Math.max(parkingBox.getX1(), detection.getX1());
  const x_right = Math.min(parkingBox.getX2(), detection.getX2());
  const y_top = Math.max(parkingBox.getY1(), detection.getY1());
  const y_bottom = Math.min(parkingBox.getY2(), detection.getY2());

  if (x_right < x_left || y_bottom < y_top) return false;

  const intersectionArea = (x_right - x_left) * (y_bottom - y_top);
  const parkingArea = (parkingBox.getX2() - parkingBox.getX1()) * (parkingBox.getY2() - parkingBox.getY1());
  const detectionArea = (detection.getX2() - detection.getX1()) * (detection.getY2() - detection.getY1());
  
  const percentageOfParking = (intersectionArea / parkingArea) * 100;
  const percentageOfDetection = (intersectionArea / detectionArea) * 100;

  // More sensitive thresholds
  if (percentageOfParking > 30) return true;  // Lowered from 50%
  if (percentageOfDetection > 50) return true; // New check
  
  // Check if detection center is in parking slot
  const xCenter = (detection.getX2() + detection.getX1()) / 2;
  const yCenter = (detection.getY2() + detection.getY1()) / 2;

  if (xCenter > parkingBox.getX1() && xCenter < parkingBox.getX2() && 
      yCenter > parkingBox.getY1() && yCenter < parkingBox.getY2()) {
    return true;
  }

  // Check if any corner of detection is in parking slot
  const corners = [
    [detection.getX1(), detection.getY1()],
    [detection.getX2(), detection.getY1()],
    [detection.getX1(), detection.getY2()],
    [detection.getX2(), detection.getY2()]
  ];

  for (const [x, y] of corners) {
    if (x > parkingBox.getX1() && x < parkingBox.getX2() && 
        y > parkingBox.getY1() && y < parkingBox.getY2()) {
      return true;
    }
  }

  return false;
}

// ✅ Load parking boxes from database
async function loadParkingBoxesFromDB(parkingLotId = 1) {
  try {
    const parkingService = new ParkingService();
    const slots = await parkingService.getParkingSlots(parkingLotId);
    
    if (!slots || slots.length === 0) {
      throw new Error(`No parking slots found for parking lot ${parkingLotId}`);
    }

    const parkingBoxes = slots.map(
      (slot) => new ParkingBox(slot.label, slot.x1, slot.y1, slot.x2, slot.y2)
    );

    return new ParkingBoxes(parkingBoxes);
  } catch (error) {
    console.error("Error loading parking boxes from database:", error);
    throw error;
  }
}

// ✅ Sort utility
function order(list) {
  return list.sort((a, b) =>
    !isNaN(a) && !isNaN(b)
      ? parseInt(a) - parseInt(b)
      : a.localeCompare(b)
  );
}

// ✅ Simple parking detection endpoint
export const processFile = async (req, res) => {
  try {
    if (!session) return res.status(500).json({ error: "Model not loaded yet" });
    if (!req.file) return res.status(400).json({ error: "No file uploaded" });

    // Load parking slots from database
    const parkingLotId = parseInt(req.query.parkingLotId) || 1;
    const parkingBoxes = await loadParkingBoxesFromDB(parkingLotId);

    // Process image
    const image = await Jimp.read(req.file.path);
    image.resize(640, 640);
    const imageData = new Float32Array(640 * 640 * 3);

    let i = 0;
    image.scan(0, 0, 640, 640, (x, y, idxPix) => {
      const r = image.bitmap.data[idxPix + 0] / 255;
      const g = image.bitmap.data[idxPix + 1] / 255;
      const b = image.bitmap.data[idxPix + 2] / 255;
      imageData[i++] = r;
      imageData[i++] = g;
      imageData[i++] = b;
    });

    // Run ONNX model
    const tensor = new ort.Tensor("float32", imageData, [1, 3, 640, 640]);
    const output = await session.run({ images: tensor });
    const predictions = output[Object.keys(output)[0]].data;

    // Find occupied slots
    const occupied = [];
    const detections = [];
    
    // First, collect all valid detections
    for (let i = 0; i < predictions.length; i += 6) {
      const [xc, yc, w, h, conf, classId] = predictions.slice(i, i + 6);
      
      // Lower confidence threshold to catch more cars
      if (conf < 0.4 || classId !== 0) continue;
      
      // Filter out very small or very large detections
      if (w < 0.02 || h < 0.02 || w > 0.9 || h > 0.9) continue;

      const x1 = xc * 640 - (w * 640) / 2;
      const y1 = yc * 640 - (h * 640) / 2;
      const x2 = xc * 640 + (w * 640) / 2;
      const y2 = yc * 640 + (h * 640) / 2;

      detections.push(new Detection(x1, y1, x2, y2, conf, "car"));
    }

    // Sort detections by confidence (highest first)
    detections.sort((a, b) => b.getConfidence() - a.getConfidence());

    // Check each parking slot against all detections
    for (const box of parkingBoxes.getParkingBoxes()) {
      let isOccupied = false;
      
      for (const detection of detections) {
        if (doesIntersect(box, detection)) {
          isOccupied = true;
          break;
        }
      }
      
      if (isOccupied) {
        occupied.push(box.getLabel());
      }
    }

    // Create simple response
    const allSlots = parkingBoxes.getParkingBoxes().map(box => box.getLabel());
    const available = allSlots.filter(slot => !occupied.includes(slot));

    res.json({
      success: true,
      occupied: occupied.sort((a, b) => parseInt(a) - parseInt(b)),
      available: available.sort((a, b) => parseInt(a) - parseInt(b)),
      total: allSlots.length,
      debug: {
        detectionsFound: detections.length,
        occupiedCount: occupied.length,
        availableCount: available.length
      }
    });

  } catch (error) {
    console.error("❌ Error:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Get all parking slots for a parking lot
export const getParkingSlots = async (req, res) => {
  try {
    const parkingLotId = parseInt(req.params.parkingLotId) || 1;
    const parkingService = new ParkingService();
    const slots = await parkingService.getParkingSlots(parkingLotId);
    
    res.json({
      success: true,
      parkingLotId: parkingLotId,
      totalSlots: slots.length,
      slots: slots
    });
  } catch (error) {
    console.error("❌ Error getting parking slots:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Create/Update parking slots for a parking lot
export const createParkingSlots = async (req, res) => {
  try {
    const parkingLotId = parseInt(req.params.parkingLotId) || 1;
    const { slots } = req.body;
    
    if (!slots || !Array.isArray(slots)) {
      return res.status(400).json({ error: "Slots array is required" });
    }
    
    const parkingService = new ParkingService();
    const createdSlots = await parkingService.registerParkingSlots(parkingLotId, slots);
    
    res.json({
      success: true,
      parkingLotId: parkingLotId,
      totalSlots: createdSlots.length,
      slots: createdSlots
    });
  } catch (error) {
    console.error("❌ Error creating parking slots:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Delete all parking slots for a parking lot
export const deleteParkingSlots = async (req, res) => {
  try {
    const parkingLotId = parseInt(req.params.parkingLotId) || 1;
    const parkingService = new ParkingService();
    const result = await parkingService.deleteParkingSlots(parkingLotId);
    
    res.json({
      success: true,
      message: result.message,
      parkingLotId: parkingLotId
    });
  } catch (error) {
    console.error("❌ Error deleting parking slots:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Get parking lot information
export const getParkingLot = async (req, res) => {
  try {
    const parkingLotId = parseInt(req.params.parkingLotId) || 1;
    const parkingService = new ParkingService();
    const parkingLot = await parkingService.getParkingLot(parkingLotId);
    
    if (!parkingLot) {
      return res.status(404).json({ error: "Parking lot not found" });
    }
    
    res.json({
      success: true,
      parkingLot: parkingLot
    });
  } catch (error) {
    console.error("❌ Error getting parking lot:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Get all parking lots
export const getAllParkingLots = async (req, res) => {
  try {
    const parkingService = new ParkingService();
    // For now, we'll just return the default parking lot
    // In a real implementation, you'd have a method to get all lots
    const parkingLot = await parkingService.getParkingLot(1);
    
    res.json({
      success: true,
      parkingLots: parkingLot ? [parkingLot] : []
    });
  } catch (error) {
    console.error("❌ Error getting parking lots:", error);
    res.status(500).json({ error: error.message });
  }
};

// ✅ Create a new parking lot
export const createParkingLot = async (req, res) => {
  try {
    const { name, description } = req.body;
    
    if (!name) {
      return res.status(400).json({ error: "Parking lot name is required" });
    }
    
    const parkingService = new ParkingService();
    const parkingLot = await parkingService.createParkingLot(name, description);
    
    res.status(201).json({
      success: true,
      parkingLot: parkingLot
    });
  } catch (error) {
    console.error("❌ Error creating parking lot:", error);
    res.status(500).json({ error: error.message });
  }
};
