import express from "express";
import multer from "multer";
import { 
  processFile, 
  getParkingSlots, 
  createParkingSlots, 
  deleteParkingSlots, 
  getParkingLot, 
  getAllParkingLots,
  createParkingLot 
} from "../controllers/modelController.js";

const router = express.Router();
const upload = multer({ dest: "uploads/" });

// Image processing endpoint
router.post("/process", upload.single("file"), processFile);

// Parking lot management
router.get("/parking-lots", getAllParkingLots); // Get all parking lots
router.get("/parking-lots/:parkingLotId", getParkingLot);
router.post("/parking-lots", createParkingLot);

// Parking slots management
router.get("/parking-lots/:parkingLotId/slots", getParkingSlots);
router.post("/parking-lots/:parkingLotId/slots", createParkingSlots);
router.delete("/parking-lots/:parkingLotId/slots", deleteParkingSlots);

export default router;
