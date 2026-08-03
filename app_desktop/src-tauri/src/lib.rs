use std::path::{Path, PathBuf};
use std::sync::Mutex;
use ort::session::Session;
use ort::value::Tensor;
use base64::{Engine as _, engine::general_purpose};
use tauri::Manager;

// App State for Tauri
struct AppState {
    yolo_session: Mutex<Session>,
    classifier_session: Mutex<Session>,
}

#[derive(serde::Serialize)]
struct ProcessResult {
    detected: bool,
    platform: String,
    crop_base64: Option<String>,
    crop_hash: Option<String>,
    box_coords: Option<(u32, u32, u32, u32)>,
}

#[derive(Clone)]
struct Detection {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    class_id: usize,
}

// ── Model path helper ────────────────────────────────────────────────────────
fn find_model_path(name: &str) -> PathBuf {
    let p1 = Path::new("..").join("model").join(name);
    if p1.exists() {
        return p1;
    }
    let p2 = Path::new("model").join(name);
    if p2.exists() {
        return p2;
    }
    // Fallback to absolute path on the user's system
    Path::new("/Users/igorluna/Desktop/HTML/Switch Game Detector/model").join(name)
}

// ── NMS helpers ──────────────────────────────────────────────────────────────
fn box_iou(a: &Detection, b: &Detection) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);

    let intersection = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    let union = area_a + area_b - intersection;

    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

fn nms(detections: &mut Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept = Vec::new();
    let mut active = vec![true; detections.len()];

    for i in 0..detections.len() {
        if !active[i] {
            continue;
        }
        kept.push(detections[i].clone());
        for j in i + 1..detections.len() {
            if active[j] {
                if box_iou(&detections[i], &detections[j]) > iou_threshold {
                    active[j] = false;
                }
            }
        }
    }
    kept
}

// ── Difference Hash (dHash) helper ───────────────────────────────────────────
fn calculate_dhash(img: &image::DynamicImage) -> String {
    let resized = img.resize_exact(9, 8, image::imageops::FilterType::Nearest);
    let gray = resized.to_luma8();
    let mut hash = 0u64;
    let mut bit_index = 0;
    
    for y in 0..8 {
        for x in 0..8 {
            let p1 = gray.get_pixel(x, y)[0];
            let p2 = gray.get_pixel(x + 1, y)[0];
            if p1 > p2 {
                hash |= 1 << bit_index;
            }
            bit_index += 1;
        }
    }
    format!("{:016x}", hash)
}

// ── Atomic config helper ─────────────────────────────────────────────────────
fn find_config_seed_path() -> Option<PathBuf> {
    let paths = [
        Path::new("config/game_correction.json").to_path_buf(),
        Path::new("../config/game_correction.json").to_path_buf(),
        Path::new("../../config/game_correction.json").to_path_buf(),
        Path::new("/Users/igorluna/Desktop/HTML/Switch Game Detector/config/game_correction.json").to_path_buf(),
    ];
    for p in &paths {
        if p.exists() {
            return Some(p.clone());
        }
    }
    None
}

fn get_config_path(app_handle: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app_handle.path().app_config_dir()
        .map_err(|e| format!("Failed to get app config dir: {}", e))?;
    
    if !dir.exists() {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create config dir {:?}: {}", dir, e))?;
    }
    
    let dest_file = dir.join("game_correction.json");
    let needs_seed = if dest_file.exists() {
        if let Ok(content) = std::fs::read_to_string(&dest_file) {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) {
                json.get("game_corrections")
                    .and_then(|v| v.as_object())
                    .map(|obj| obj.len() < 5)
                    .unwrap_or(true)
            } else {
                true
            }
        } else {
            true
        }
    } else {
        true
    };

    if needs_seed {
        if let Some(src_file) = find_config_seed_path() {
            let _ = std::fs::copy(&src_file, &dest_file);
        } else if !dest_file.exists() {
            let default_val = serde_json::json!({
                "game_corrections": {},
                "image_hashes": {},
                "fuzzy_matching": { "threshold": 70 },
                "false_positives": []
            });
            let content = serde_json::to_string_pretty(&default_val).unwrap();
            let _ = std::fs::write(&dest_file, content);
        }
    }
    Ok(dest_file)
}

fn save_config_atomic(path: &Path, config: serde_json::Value) -> Result<(), String> {
    let parent = path.parent().ok_or_else(|| "Invalid config path".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config dir: {}", e))?;
    
    let tmp_path = path.with_extension("tmp");
    let content = serde_json::to_string_pretty(&config)
        .map_err(|e| format!("Serialization error: {}", e))?;
    std::fs::write(&tmp_path, content)
        .map_err(|e| format!("Failed to write temp config: {}", e))?;
    std::fs::rename(&tmp_path, path)
        .map_err(|e| format!("Atomic write error: {}", e))?;
    Ok(())
}

// ── Tauri Commands ───────────────────────────────────────────────────────────

#[tauri::command]
fn get_corrections_config(app_handle: tauri::AppHandle) -> Result<serde_json::Value, String> {
    let path = get_config_path(&app_handle)?;
    if path.exists() {
        let content = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read config: {}", e))?;
        let json: serde_json::Value = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse config: {}", e))?;
        Ok(json)
    } else {
        Ok(serde_json::json!({
            "game_corrections": {},
            "image_hashes": {},
            "fuzzy_matching": { "threshold": 70 },
            "false_positives": []
        }))
    }
}

#[tauri::command]
fn save_correction_to_config(
    app_handle: tauri::AppHandle,
    raw_ocr: String,
    corrected_name: String,
    image_hash: Option<String>,
) -> Result<(), String> {
    let path = get_config_path(&app_handle)?;
    let mut config = if path.exists() {
        let content = std::fs::read_to_string(&path).unwrap_or_default();
        serde_json::from_str(&content).unwrap_or_else(|_| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };

    if config.get("game_corrections").is_none() {
        config["game_corrections"] = serde_json::json!({});
    }
    config["game_corrections"][raw_ocr] = serde_json::Value::String(corrected_name.clone());

    if let Some(hash) = image_hash {
        if config.get("image_hashes").is_none() {
            config["image_hashes"] = serde_json::json!({});
        }
        config["image_hashes"][hash] = serde_json::Value::String(corrected_name);
    }

    save_config_atomic(&path, config)?;
    Ok(())
}

#[tauri::command]
fn save_false_positive_to_config(
    app_handle: tauri::AppHandle,
    raw_ocr: String,
) -> Result<(), String> {
    let path = get_config_path(&app_handle)?;
    let mut config = if path.exists() {
        let content = std::fs::read_to_string(&path).unwrap_or_default();
        serde_json::from_str(&content).unwrap_or_else(|_| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };

    if config.get("false_positives").is_none() {
        config["false_positives"] = serde_json::json!([]);
    }
    if let Some(arr) = config["false_positives"].as_array_mut() {
        if !arr.iter().any(|v| v.as_str() == Some(&raw_ocr)) {
            arr.push(serde_json::Value::String(raw_ocr));
        }
    }

    save_config_atomic(&path, config)?;
    Ok(())
}

fn get_catalog_path(app_handle: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app_handle.path().app_config_dir()
        .map_err(|e| format!("Failed to get app config dir: {}", e))?;
    
    if !dir.exists() {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create config dir {:?}: {}", dir, e))?;
    }
    
    Ok(dir.join("game_catalog.json"))
}

#[tauri::command]
fn get_game_catalog(app_handle: tauri::AppHandle) -> Result<serde_json::Value, String> {
    let path = get_catalog_path(&app_handle)?;
    if path.exists() {
        let content = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read catalog: {}", e))?;
        let json: serde_json::Value = serde_json::from_str(&content)
            .map_err(|e| format!("Failed to parse catalog: {}", e))?;
        Ok(json)
    } else {
        Ok(serde_json::json!([]))
    }
}

#[tauri::command]
fn add_to_catalog(
    app_handle: tauri::AppHandle,
    timestamp: String,
    platform: String,
    franchise: String,
    title: String,
    raw_ocr: String,
) -> Result<(), String> {
    let path = get_catalog_path(&app_handle)?;
    let mut catalog = if path.exists() {
        let content = std::fs::read_to_string(&path).unwrap_or_default();
        serde_json::from_str::<Vec<serde_json::Value>>(&content).unwrap_or_default()
    } else {
        Vec::new()
    };

    let item = serde_json::json!({
        "timestamp": timestamp,
        "platform": platform,
        "franchise": franchise,
        "title": title,
        "raw_ocr": raw_ocr
    });

    catalog.push(item);

    let content = serde_json::to_string_pretty(&catalog)
        .map_err(|e| format!("Serialization error: {}", e))?;
    std::fs::write(&path, content)
        .map_err(|e| format!("Failed to write catalog file: {}", e))?;

    Ok(())
}

#[tauri::command]
fn clear_game_catalog(app_handle: tauri::AppHandle) -> Result<(), String> {
    let path = get_catalog_path(&app_handle)?;
    let content = serde_json::to_string_pretty(&serde_json::json!([]))
        .map_err(|e| format!("Serialization error: {}", e))?;
    std::fs::write(&path, content)
        .map_err(|e| format!("Failed to write catalog file: {}", e))?;
    Ok(())
}

#[tauri::command]
fn save_cover_image(
    app_handle: tauri::AppHandle,
    hash: String,
    title: String,
    crop_base64: String,
) -> Result<(), String> {
    let dir = app_handle.path().app_config_dir()
        .map_err(|e| format!("Failed to get app config dir: {}", e))?
        .join("covers");
    
    if !dir.exists() {
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Failed to create covers dir: {}", e))?;
    }
    
    let clean_b64 = if crop_base64.starts_with("data:") {
        crop_base64.split(',').nth(1).unwrap_or(&crop_base64)
    } else {
        &crop_base64
    };
    
    let bytes = general_purpose::STANDARD.decode(clean_b64)
        .map_err(|e| format!("Base64 decode error: {}", e))?;
        
    // Sanitize title to make it safe for filenames
    let safe_title = title.chars().map(|c| {
        if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
            c
        } else {
            '_'
        }
    }).collect::<String>().replace(" ", "_");
    
    let filename = format!("{}_{}.png", safe_title, hash);
    let path = dir.join(filename);
    
    std::fs::write(&path, bytes)
        .map_err(|e| format!("Failed to write cover image: {}", e))?;
        
    Ok(())
}

#[tauri::command]
fn process_frame(
    image_base64: String,
    state: tauri::State<'_, AppState>,
) -> Result<ProcessResult, String> {
    // Decode base64
    let clean_b64 = if image_base64.starts_with("data:") {
        image_base64.split(',').nth(1).unwrap_or(&image_base64)
    } else {
        &image_base64
    };
    
    let bytes = general_purpose::STANDARD.decode(clean_b64)
        .map_err(|e| format!("Base64 decode error: {}", e))?;

    // Load image
    let img = image::load_from_memory(&bytes)
        .map_err(|e| format!("Image load error: {}", e))?;

    let orig_w = img.width() as f32;
    let orig_h = img.height() as f32;

    // ── Preprocess for YOLO (640x640) ────────────────────────────────────────
    let yolo_resized = img.resize_exact(640, 640, image::imageops::FilterType::Triangle);
    let yolo_rgb = yolo_resized.to_rgb8();

    // Optimize: Pre-allocate flat vec and fill via raw buffer copy
    let mut yolo_input = vec![0.0f32; 1 * 3 * 640 * 640];
    let rgb_raw = yolo_rgb.as_raw();
    let channel_stride = 640 * 640;
    
    for y in 0..640 {
        let row_offset = y * 640;
        for x in 0..640 {
            let idx = (row_offset + x) * 3;
            let pixel_idx = row_offset + x;
            yolo_input[pixel_idx] = rgb_raw[idx] as f32 / 255.0;
            yolo_input[channel_stride + pixel_idx] = rgb_raw[idx + 1] as f32 / 255.0;
            yolo_input[2 * channel_stride + pixel_idx] = rgb_raw[idx + 2] as f32 / 255.0;
        }
    }

    // Run YOLO session
    let mut yolo_session = state.yolo_session.lock().map_err(|e| e.to_string())?;
    let yolo_outputs = yolo_session.run(ort::inputs![Tensor::from_array(([1, 3, 640, 640], yolo_input)).map_err(|e| e.to_string())?])
        .map_err(|e| format!("YOLO run error: {}", e))?;
    
    let (_yolo_shape, yolo_slice) = yolo_outputs[0].try_extract_tensor::<f32>()
        .map_err(|e| format!("YOLO output extract error: {}", e))?;

    // Parse boxes (YOLOv11 output is shape [1, 84, 8400])
    let num_detections = 8400;
    let num_classes = 80;
    let mut detections = Vec::new();

    for col in 0..num_detections {
        let xc = yolo_slice[0 * 8400 + col];
        let yc = yolo_slice[1 * 8400 + col];
        let w = yolo_slice[2 * 8400 + col];
        let h = yolo_slice[3 * 8400 + col];

        // Find max class
        let mut max_score = 0.0;
        let mut max_class_id = 0;
        for cls in 0..num_classes {
            let score = yolo_slice[(4 + cls) * 8400 + col];
            if score > max_score {
                max_score = score;
                max_class_id = cls;
            }
        }

        // Ignore people & vehicle classes (0..7)
        if max_score > 0.35 && max_class_id >= 8 {
            detections.push(Detection {
                x1: xc - w / 2.0,
                y1: yc - h / 2.0,
                x2: xc + w / 2.0,
                y2: yc + h / 2.0,
                score: max_score,
                class_id: max_class_id,
            });
        }
    }

    let final_detections = nms(&mut detections, 0.45);

    // ── Run ResNet Classification on each box ────────────────────────────────
    for det in final_detections {
        let scale_x = orig_w / 640.0;
        let scale_y = orig_h / 640.0;

        let x1 = (det.x1 * scale_x).clamp(0.0, orig_w - 1.0) as u32;
        let y1 = (det.y1 * scale_y).clamp(0.0, orig_h - 1.0) as u32;
        let x2 = (det.x2 * scale_x).clamp(0.0, orig_w - 1.0) as u32;
        let y2 = (det.y2 * scale_y).clamp(0.0, orig_h - 1.0) as u32;

        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        let crop_w = x2 - x1;
        let crop_h = y2 - y1;
        if crop_w < 40 || crop_h < 40 {
            continue;
        }

        let crop = img.crop_imm(x1, y1, crop_w, crop_h);
        
        // Preprocess for ResNet-18 (224x224)
        let resnet_resized = crop.resize_exact(224, 224, image::imageops::FilterType::Triangle);
        let resnet_rgb = resnet_resized.to_rgb8();

        let mut resnet_input = vec![0.0f32; 1 * 3 * 224 * 224];
        let rgb_raw = resnet_rgb.as_raw();
        let channel_stride = 224 * 224;
        let mean = [0.485, 0.456, 0.406];
        let std = [0.229, 0.224, 0.225];

        for y in 0..224 {
            let row_offset = y * 224;
            for x in 0..224 {
                let idx = (row_offset + x) * 3;
                let pixel_idx = row_offset + x;
                resnet_input[pixel_idx] = (rgb_raw[idx] as f32 / 255.0 - mean[0]) / std[0];
                resnet_input[channel_stride + pixel_idx] = (rgb_raw[idx + 1] as f32 / 255.0 - mean[1]) / std[1];
                resnet_input[2 * channel_stride + pixel_idx] = (rgb_raw[idx + 2] as f32 / 255.0 - mean[2]) / std[2];
            }
        }

        // Run ResNet Classifier
        let mut classifier_session = state.classifier_session.lock().map_err(|e| e.to_string())?;
        let class_outputs = classifier_session.run(ort::inputs![Tensor::from_array(([1, 3, 224, 224], resnet_input)).map_err(|e| e.to_string())?])
            .map_err(|e| format!("Classifier run error: {}", e))?;
        
        let (_class_shape, class_slice) = class_outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| format!("Classifier output extract error: {}", e))?;

        // Output logits shape [1, 2] -> [not_switch_box, switch_box]
        let logits = [class_slice[0], class_slice[1]];
        let max_logit = logits[0].max(logits[1]);
        let e0 = (logits[0] - max_logit).exp();
        let e1 = (logits[1] - max_logit).exp();
        let prob_switch = e1 / (e0 + e1);

        if prob_switch > 0.60 {
            // Preprocess crop for OCR:
            let w = crop.width();
            let h = crop.height();
            let margin_x = (w as f32 * 0.10) as u32;
            let margin_y = (h as f32 * 0.10) as u32;
            let inner_w = w.saturating_sub(margin_x * 2);
            let inner_h = h.saturating_sub(margin_y * 2);
            
            let ocr_source_img = if inner_w >= 20 && inner_h >= 20 {
                crop.crop_imm(margin_x, margin_y, inner_w, inner_h)
            } else {
                crop.clone()
            };

            // 1. Scale the crop so the max dimension is exactly 400px (Tesseract's optimal font scale range)
            let max_dim = ocr_source_img.width().max(ocr_source_img.height()) as f32;
            let scale = 400.0 / max_dim;
            let (new_w, new_h) = if (scale - 1.0).abs() > 0.05 {
                ((ocr_source_img.width() as f32 * scale) as u32, (ocr_source_img.height() as f32 * scale) as u32)
            } else {
                (ocr_source_img.width(), ocr_source_img.height())
            };
            
            // Resize using CatmullRom filter for sharp edge preservation
            let ocr_crop = ocr_source_img.resize(new_w, new_h, image::imageops::FilterType::CatmullRom);
            
            // Convert to grayscale to remove background color noise
            let mut ocr_crop_gray = ocr_crop.to_luma8();
            
            // Perform min-max contrast stretching to enhance text clarity and preserve soft background gradients
            let mut min_val = 255u8;
            let mut max_val = 0u8;
            for &pixel in ocr_crop_gray.pixels() {
                let v = pixel.0[0];
                if v < min_val { min_val = v; }
                if v > max_val { max_val = v; }
            }
            
            if max_val > min_val {
                let range = (max_val - min_val) as f32;
                for pixel in ocr_crop_gray.pixels_mut() {
                    let v = pixel.0[0];
                    let norm = (v - min_val) as f32 / range;
                    let new_v = (norm * 255.0).clamp(0.0, 255.0) as u8;
                    pixel.0[0] = new_v;
                }
            }
            
            // Invert if mostly dark to standardize on black text on white background (Tesseract preference)
            let mut total_brightness: u64 = 0;
            for &pixel in ocr_crop_gray.pixels() {
                total_brightness += pixel.0[0] as u64;
            }
            let avg_brightness = total_brightness / (ocr_crop_gray.len() as u64);
            if avg_brightness < 127 {
                for pixel in ocr_crop_gray.pixels_mut() {
                    pixel.0[0] = 255 - pixel.0[0];
                }
            }

            // Calculate Difference Hash (dHash) for matching
            let dhash = calculate_dhash(&ocr_crop);

            // Encode preprocessed Switch crop as base64 PNG
            let mut crop_bytes = Vec::new();
            ocr_crop_gray.write_to(&mut std::io::Cursor::new(&mut crop_bytes), image::ImageOutputFormat::Png)
                .map_err(|e| format!("Failed to encode crop to PNG: {}", e))?;
            let crop_base64 = general_purpose::STANDARD.encode(&crop_bytes);

            return Ok(ProcessResult {
                detected: true,
                platform: "SWITCH".to_string(),
                crop_base64: Some(crop_base64),
                crop_hash: Some(dhash),
                box_coords: Some((x1, y1, x2, y2)),
            });
        }
    }

    Ok(ProcessResult {
        detected: false,
        platform: "—".to_string(),
        crop_base64: None,
        crop_hash: None,
        box_coords: None,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Determine model file paths
    let yolo_path = find_model_path("yolo11n.onnx");
    let classifier_path = find_model_path("switch_box_classifier.onnx");

    println!("[RUST] Loading YOLO model from: {:?}", yolo_path);
    println!("[RUST] Loading Classifier model from: {:?}", classifier_path);

    // Initialize ORT sessions
    let yolo_session = Session::builder()
        .unwrap()
        .commit_from_file(yolo_path)
        .unwrap();

    let classifier_session = Session::builder()
        .unwrap()
        .commit_from_file(classifier_path)
        .unwrap();

    let app_state = AppState {
        yolo_session: Mutex::new(yolo_session),
        classifier_session: Mutex::new(classifier_session),
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![
            process_frame,
            get_corrections_config,
            save_correction_to_config,
            save_false_positive_to_config,
            get_game_catalog,
            add_to_catalog,
            clear_game_catalog,
            save_cover_image
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
