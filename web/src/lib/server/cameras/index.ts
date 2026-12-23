import path from 'node:path';
import { DATA_DIRECTORY, DETECTOR_EXECUTABLE } from '../application-paths';
import { detectorFfmpeg } from '../ffmpeg.ts';
import { webLog } from '../web-log.ts';
import { CameraChecks } from './checks.ts';
import { cameraSoftwareMissing, cameraStream } from './connection.ts';

export { discoverCameras, resolveCameraStream } from './discovery.ts';
export { CameraConnectionError } from './connection.ts';

export const cameraChecks = new CameraChecks(path.join(DATA_DIRECTORY, '.camera-checks'));

let software: Promise<string> | undefined;

/** The FFmpeg that reads cameras for the application, looked up once. */
export async function cameraSoftware(): Promise<string> {
	software ??= detectorFfmpeg(DETECTOR_EXECUTABLE);
	try {
		return await software;
	} catch (cause) {
		software = undefined;
		webLog.error('Could not find FFmpeg', cause);
		throw cameraSoftwareMissing();
	}
}

/** Takes a picture of the camera at this address, to see and then save it. */
export async function connectCamera(source: string, signal?: AbortSignal) {
	return cameraChecks.check(cameraStream(source), await cameraSoftware(), signal);
}
