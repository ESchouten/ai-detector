import { dev } from '$app/env';
import path from 'node:path';

/** The desktop application sets the variable before it loads this server. */
export const DATA_DIRECTORY = path.resolve(process.env.AIDETECTOR_DATA_DIR || '.');
export const CONFIG_PATH = path.join(DATA_DIRECTORY, 'config.json');
export const APP_CONFIG_PATH = path.join(DATA_DIRECTORY, 'app.json');
export const DETECTIONS_DIR = path.join(DATA_DIRECTORY, 'detections');

/** In a source checkout this is the detector beside this application, installed with uv. */
const detectorDirectory = dev
	? path.resolve('../detector/.venv', process.platform === 'win32' ? 'Scripts' : 'bin')
	: path.join(path.dirname(process.execPath), 'detector');
export const DETECTOR_EXECUTABLE =
	process.env.AIDETECTOR_EXECUTABLE ??
	path.join(detectorDirectory, process.platform === 'win32' ? 'aidetector.exe' : 'aidetector');
